"""Drive the FreeDAWm browser app through editing, WebAudio and a project round trip."""
import argparse
from array import array
import base64
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import sys
from threading import Thread
import wave
import zipfile

from playwright.sync_api import expect, sync_playwright


def fixture():
    audio = io.BytesIO()
    with wave.open(audio, 'wb') as wav:
        wav.setparams((1, 2, 48000, 0, 'NONE', ''))
        samples = array('h', (int(6500 * math.sin(2 * math.pi * 440 * i / 48000)) for i in range(96000)))
        if sys.byteorder != 'little':
            samples.byteswap()
        wav.writeframes(samples.tobytes())
    return audio.getvalue()


# Observe the samples CPAL schedules in the real WebAudio graph.
PROBE = """
Object.defineProperty(window, 'webosQaAudio', {
  value: { peak: 0, nonzeroBlocks: 0, outputChannels: [] }
});
const start = AudioBufferSourceNode.prototype.start;
AudioBufferSourceNode.prototype.start = function(...args) {
  const result = start.apply(this, args);
  const buffer = this.buffer;
  if (buffer) {
    const stats = window.webosQaAudio;
    if (!stats.outputChannels.includes(buffer.numberOfChannels)) {
      stats.outputChannels.push(buffer.numberOfChannels);
    }
    let peak = 0;
    for (let channel = 0; channel < buffer.numberOfChannels; channel++) {
      for (const sample of buffer.getChannelData(channel)) peak = Math.max(peak, Math.abs(sample));
    }
    stats.peak = Math.max(stats.peak, peak);
    if (peak > 0.001) stats.nonzeroBlocks++;
  }
  return result;
};
"""
STORE = """async () => {
  try {
    const bytes = await window.freedawmStore.get('session.json');
    return bytes ? new TextDecoder().decode(bytes) : '';
  } catch {
    return '';
  }
}"""


def drag(view, name, content):
    data = view.evaluate_handle("""({name, data}) => {
      const bytes = Uint8Array.from(atob(data), ch => ch.charCodeAt(0));
      const payload = new DataTransfer();
      payload.items.add(new File([bytes], name));
      return payload;
    }""", {'name': name, 'data': base64.b64encode(content).decode()})
    canvas = view.locator('#soundcraft_canvas')
    for event in ('dragenter', 'dragover', 'drop'):
        canvas.dispatch_event(event, {'dataTransfer': data})
    data.dispose()


def await_session(view, source_name):
    for _ in range(50):
        raw = view.evaluate(STORE)
        if source_name in raw:
            return json.loads(raw)
        view.page.wait_for_timeout(250)
    raise AssertionError('Edited audio source did not persist to the browser project.')


def archive_project(file):
    with zipfile.ZipFile(file) as package:
        project, = [n for n in package.namelist() if n.endswith('.fdawm')]
        media = {n: package.read(n) for n in package.namelist() if n.startswith('Audio Files/')}
        return json.loads(package.read(project)), media


def wait_ready(view):
    expect(view.locator('#soundcraft_canvas')).to_be_visible(timeout=60000)
    expect(view.locator('#soundcraft_loading')).to_have_count(0, timeout=60000)


def play_clip(page, view):
    page.keyboard.press('Home')
    page.keyboard.press('Space')
    for _ in range(40):
        stats = view.evaluate('() => window.webosQaAudio')
        if stats['nonzeroBlocks'] >= 3:
            break
        page.wait_for_timeout(250)
    assert stats['nonzeroBlocks'] >= 3 and stats['peak'] > 0.005, stats
    assert stats['outputChannels'] == [2], stats
    page.keyboard.press('Space')
    return stats


def run(args, url):
    errors = []
    console = []
    marker = 'WebOS browser audio QA'
    download = args.output / 'editable.fdawmz'
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.chrome, args=[
            '--disable-dev-shm-usage', '--use-gl=angle', '--use-angle=swiftshader',
            '--enable-unsafe-swiftshader', '--enable-unsafe-webgpu',
        ])

        def launch():
            context = browser.new_context(viewport={'width': 1240, 'height': 850}, accept_downloads=True)
            context.add_init_script(PROBE)
            page = context.new_page()
            page.on('pageerror', lambda e: errors.append(str(e)))
            page.on('console', lambda msg: console.append(msg.text)
                    if msg.type in ('warning', 'error') or 'audio device:' in msg.text else None)
            page.goto(url, wait_until='domcontentloaded', timeout=45000)
            wait_ready(page)
            return context, page

        page = None
        try:
            first, page = launch()
            canvas = page.locator('#soundcraft_canvas')
            canvas.click(position={'x': 550, 'y': 170})
            page.keyboard.press('Home')
            drag(page, marker + '.wav', fixture())
            # A Page is its own main Frame for the application, including its OPFS API.
            created = await_session(page.main_frame, marker)
            assert created['sources'], created.keys()
            stats = play_clip(page, page)
            page.screenshot(path=args.output/'edited.png', timeout=8000)

            with page.expect_download(timeout=15000) as pending:
                page.keyboard.press('Control+s')
                page.wait_for_timeout(750)
                page.keyboard.press('Enter')
            pending.value.save_as(download)
            document, media = archive_project(download)
            assert marker in json.dumps(document, ensure_ascii=False)
            saved_media = [bits for path, bits in media.items() if marker in path]
            assert len(saved_media) == 1 and len(saved_media[0]) > 48000
            first.close()

            second, page = launch()
            assert not page.evaluate(STORE)
            drag(page, 'editable.fdawmz', download.read_bytes())
            restored = await_session(page.main_frame, marker)
            assert restored['tracks'] == created['tracks']
            page.locator('#soundcraft_canvas').click(position={'x': 550, 'y': 170})
            reopened_audio = play_clip(page, page)
            page.screenshot(path=args.output/'reopened.png', timeout=8000)
            second.close()
            assert not errors, errors
            assert not any('panicked at' in message for message in console), console
            result = {'startup': 'pass', 'output': stats, 'projectName': document.get('name'),
                      'editedAudioSource': marker, 'projectArchiveBytes': download.stat().st_size,
                      'reopenedWithEdits': True, 'reopenedOutput': reopened_audio}
            (args.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
            print(json.dumps(result))
        except BaseException:
            if page is not None:
                try:
                    page.screenshot(path=args.output/'failed.png', timeout=8000)
                except Exception:
                    pass
            raise
        finally:
            (args.output/'console.json').write_text(json.dumps({'errors': errors, 'console': console}, indent=2)+'\n')
            browser.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--chrome', required=True)
    args = parser.parse_args()
    args.output.mkdir()
    server = ThreadingHTTPServer(('127.0.0.1', 0),
                                 functools.partial(SimpleHTTPRequestHandler, directory=args.site))
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        run(args, f'http://127.0.0.1:{server.server_port}/?empty')
    finally:
        server.shutdown()
