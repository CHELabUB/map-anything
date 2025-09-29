# Run with GPU + local mount (optional mount for outputs/images)
container_name=cv2x
# define the path to your workspace
# this folder will appear as /ws in the container
workspace_path=/mnt/c/Users/chaozheh/Documents/ws/map-anything
# define the image name, we use cv2x:v1 usually
image_name=mapanything:local

docker run --rm -it --gpus all \
  -e MAPANYTHING_MODEL=facebook/map-anything-apache \
  -v $workspace_path:/workspace/map-anything \
  -v $workspace_path/outputs:/outputs \
  $image_name bash