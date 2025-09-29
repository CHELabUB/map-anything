run_name=20250919_test9
run_folder=test_run/$run_name
python demo_infer_and_save_multi_view.py $run_folder/image_examples --out $run_folder/outputs_npz
python viz_demo_pointcloud_multi.py $run_folder/outputs_npz/sequence.npz --outdir $run_folder/outputs_viz

python demo_infer_and_save.py $run_folder/image_examples --outdir $run_folder/outputs_npz_single
python viz_demo_pointcloud.py $run_folder/outputs_npz_single/view_000.npz --outdir $run_folder/outputs_viz_single