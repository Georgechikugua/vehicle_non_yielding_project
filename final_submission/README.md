# Final submission (report and presentation)

| File | What it is |
| --- | --- |
| `final_report.pdf` | Two-page final report (A4) |
| `final_presentation.pptx` | About six minutes, 11 slides plus one backup slide, speaker notes on every slide |
| `demo/single_clip_demo.mp4`, `demo/single_clip_demo.gif` | Single-clip demo: `scripts/infer_clip.py` on two test clips (the GIF is on slide 10) |
| `figures/report_results.png` | Figure 1 of the report |
| `figures/figure_data.json` | Every number used in the report and the slides |

The presentation, the demo media and the frame images used by the slides contain Crosswalk video frames. The
dataset terms forbid redistribution, so these files are not in the repository; rebuild them from a local copy of
the official data with the steps below.

All numbers come from saved results: the step-3 validation runs, `configs/final_locked.json` and the single
step-4 test evaluation in `outputs/final/step4/`. Nothing here re-trains or re-scores a model.

## Rebuild

1. Figures and numbers, in the project environment (matplotlib, OpenCV):
   `python final_submission/make_figures.py`
2. Demo video (needs ffmpeg; reads `outputs/final/step5/*.json`):
   `python final_submission/make_demo_media.py`
3. Report, with any Python that has reportlab and the Times New Roman fonts:
   `python final_submission/build_report.py`
4. Slides, with Node and pptxgenjs:
   `NODE_PATH=<node_modules containing pptxgenjs> node final_submission/build_slides.js <pptx skill>/scripts/apply_theme.js`

To add a team contribution line to the report, set `CONTRIBUTIONS` near the top of `build_report.py` and rebuild.
