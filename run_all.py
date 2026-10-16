"""Run every Task 17 notebook in order (needs: pip install jupyter nbconvert tensorflow ...).
Usage:  python run_all.py       The summary notebook runs last so it can read every phase's saved scores."""
import subprocess, sys

ORDER = ["01_default_dnn_configurations.ipynb", "02_tensorflow_tour_numpy.ipynb", "03_custom_loss_huber.ipynb",
         "04_custom_components_metrics.ipynb", "05_custom_layers_models.ipynb", "06_autodiff_gradients.ipynb",
         "07_custom_training_loops.ipynb", "08_tf_functions_capstone.ipynb", "09_exercises.ipynb",
         "10_task17_final_scores_summary.ipynb"]
for nb in ORDER:
    print(f"\n=== running {nb} ===", flush=True)
    r = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                        "--ExecutePreprocessor.timeout=7200", nb])
    if r.returncode != 0:
        sys.exit(f"FAILED: {nb}")
print("\nDone. Scores: results_task17/task17_overall_scores.csv / .md")
