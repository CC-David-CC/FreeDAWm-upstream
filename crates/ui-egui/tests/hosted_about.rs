//! The WebOS About panel keeps the author and license credit in the workstation.
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use soundcraft_ui_egui::{Services, SoundApp};

#[test]
fn hosted_about_keeps_the_credits_and_omits_the_project_link() {
    for workspace in [true, false] {
        let mut app = SoundApp::new(soundcraft_engine::demo::demo_engine(), None, Services { workspace, ..Default::default() });
        app.ui.show_about = true;
        let mut harness = Harness::builder().with_size(vec2(1400.0, 900.0)).build_ui_state(
            |ui, app: &mut SoundApp| {
                app.logic(&ui.ctx().clone());
                app.ui(ui);
            },
            app,
        );
        harness.run_steps(4);
        harness.get_by_label_contains("Dual-licensed MIT OR Apache-2.0.");
        assert_eq!(harness.query_by_label("Source code and issues").is_some(), !workspace);
    }
}
