# Shared setup for the other scripts. Use it with: source scripts/common.sh

# Usual tool folders, in case they are not in PATH.
for dir in /usr/local/cuda/bin /opt/bin; do
  if [ -d "$dir" ]; then PATH="$PATH:$dir"; fi
done
export PATH

# The folder with the real NVIDIA driver library must come first. Some
# machines put a placeholder library in front of it, which hides the GPU.
for dir in /usr/lib/x86_64-linux-gnu /usr/lib64-nvidia; do
  if [ -e "$dir/libcuda.so.1" ]; then
    export LD_LIBRARY_PATH="$dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
done
