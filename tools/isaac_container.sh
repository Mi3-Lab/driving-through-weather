#!/bin/bash
# Runs Isaac Sim's Python inside a Singularity/Apptainer container. For clusters where Isaac Sim cannot be installed
# directly: point ISAAC_PYTHON in env.sh to this file. Needs
#   ISAAC_IMAGE   the container image, made with: singularity pull docker://nvcr.io/nvidia/isaac-sim:6.2.0
#   ISAAC_CACHE   a writable folder for shader caches and logs; a local disk is much faster than a network drive
set -euo pipefail
: "${ISAAC_IMAGE:?set ISAAC_IMAGE in env.sh}" "${ISAAC_CACHE:?set ISAAC_CACHE in env.sh}"
container=$(command -v singularity || command -v apptainer) || {
  echo "Neither singularity nor apptainer was found. On clusters, load it first: module load singularity (or apptainer, singularityce)" >&2
  exit 1
}
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
assets=${SMOKEDRIVE_ASSETS:-$(readlink -f "$repo/assets")}
run_dir=${!#}                 # the simulator's last argument
cache=$ISAAC_CACHE
mkdir -p "$cache"/{home,kit_cache,kit_data,drivers,libraries,tmp}

# Docker images get the host's Vulkan and EGL drivers from NVIDIA's runtime. Singularity's --nv brings most libraries, but
# neither these two description files nor the libraries that are new since driver version 600.
cat > "$cache/drivers/vulkan.json" <<'JSON'
{"file_format_version": "1.0.1", "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.4.341"}}
JSON
cat > "$cache/drivers/egl.json" <<'JSON'
{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}
JSON
for library in /usr/lib64/lib{nvidia-,nvoptix,GLX_nvidia,EGL_nvidia,GLESv1_CM_nvidia,GLESv2_nvidia,cuda,nvcuvid}*.so*; do
  case $library in *container*|*gtk*|*pkcs11*|*'*'*) continue ;; esac
  ln -sf "/host_lib64/$(basename "$library")" "$cache/libraries/"
done

# /tmp comes first, because the repository or the run folder may be inside it
binds=(-B "$cache/tmp:/tmp" -B "$repo:$repo:ro" -B "$run_dir:$run_dir" -B "$cache/home:/home/omni"
       -B "$cache/kit_cache:/isaac-sim/kit/cache" -B "$cache/kit_data:/isaac-sim/kit/data" -B "$cache/drivers:/drivers"
       -B "$cache/libraries:/host_libraries" -B /usr/lib64:/host_lib64:ro)
[ -d /usr/share/nvidia ] && binds+=(-B /usr/share/nvidia:/usr/share/nvidia:ro)
binds+=(-B "$assets:$assets:ro")

exec "$container" exec --nv --cleanenv --containall --writable-tmpfs --home "$cache/home:/home/omni" "${binds[@]}" \
  --env "ACCEPT_EULA=Y,OMNI_KIT_ACCEPT_EULA=YES${PRIVACY_CONSENT:+,PRIVACY_CONSENT=$PRIVACY_CONSENT}" \
  --env "LD_LIBRARY_PATH=/host_libraries,VK_ICD_FILENAMES=/drivers/vulkan.json,VK_DRIVER_FILES=/drivers/vulkan.json" \
  --env "__EGL_VENDOR_LIBRARY_FILENAMES=/drivers/egl.json" \
  --env "SMOKEDRIVE_GPU=${SMOKEDRIVE_GPU:-0},CUDA_DEVICE_ORDER=PCI_BUS_ID" \
  --env "SMOKEDRIVE_ASSETS=${SMOKEDRIVE_ASSETS:-},PYTHONDONTWRITEBYTECODE=1" \
  --pwd /isaac-sim "$ISAAC_IMAGE" /isaac-sim/python.sh "$@"
