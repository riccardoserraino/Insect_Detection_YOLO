# ==============================================================================
# STAGE 1: Base image for Artificial Intelligence and Computer Vision
# ==============================================================================
FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04 AS base-ai

# ------------------------------------------------------------------------------
# CHANGED:
# - TORCH_CUDA_ARCH_LIST changed from 8.x -> 6.1 for GTX 1080 Ti (Pascal)
# - Added NCCL envs for future multi-GPU support
# ------------------------------------------------------------------------------
ENV DEBIAN_FRONTEND=noninteractive \
    TORCH_CUDA_ARCH_LIST="6.1+PTX" \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    CUDA_HOME=/usr/local/cuda-11.8 \
    NCCL_DEBUG=INFO \
    PATH=/usr/local/cuda-11.8/bin:$PATH \
    LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH


RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    wget \
    curl \
    tmux \
    ffmpeg \
    libsm6 \
    libxext6 \
    libgl1-mesa-glx \
    build-essential \
    cmake \
    ninja-build \
    libopencv-dev \
    libpcl-dev \
    libboost-all-dev \
    libyaml-cpp-dev \
    libgeographic-dev \
    libceres-dev \
    unzip \
    sudo \
    gdb \
    locales \
    python3 \
    python3-pip \
    && locale-gen en_US en_US.UTF-8 \
    && update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

ENV LANG=en_US.UTF-8

# ------------------------------------------------------------------------------
# Install PyTorch
# ------------------------------------------------------------------------------
RUN pip3 install \
    torch==2.7.1 \
    torchvision==0.22.1 \
    torchaudio==2.7.1 \
    --index-url https://download.pytorch.org/whl/cu118

# ------------------------------------------------------------------------------
# Core scientific computing packages
# ------------------------------------------------------------------------------
RUN pip3 install \
    "numpy<2" \
    opencv-python \
    imageio \
    scikit-learn \
    numba \
    pandas \
    pillow \
    tqdm \
    rich

# ------------------------------------------------------------------------------
# 3D processing and visualization
# ------------------------------------------------------------------------------
RUN pip3 install \
    open3d \
    transforms3d \
    viser \
    plotly \
    streamlit

# ------------------------------------------------------------------------------
# PyTorch ecosystem packages
# ------------------------------------------------------------------------------
RUN pip3 install \
    torchmetrics \
    tensorboard \
    tensorly \
    pybind11

# ------------------------------------------------------------------------------
# Computer vision / SLAM / robotics math
# ------------------------------------------------------------------------------
RUN pip3 install \
    pycolmap \
    gtsam \
    tyro \
    splines \
    nerfview

# ------------------------------------------------------------------------------
# Experiment tracking and utilities
# ------------------------------------------------------------------------------
RUN pip3 install \
    wandb \
    ultralytics

# ------------------------------------------------------------------------------
# CHANGED:
# - cupy-cuda12x -> cupy-cuda11x
# - Must match CUDA 11.8 runtime
# ------------------------------------------------------------------------------
RUN pip3 install cupy-cuda11x

# ------------------------------------------------------------------------------
# xFormers
#
# NOTE:
# GTX 1080 Ti does NOT have Tensor Cores.
# xformers may not provide major speedups.
# ------------------------------------------------------------------------------
RUN pip3 install -U xformers \
    --index-url https://download.pytorch.org/whl/cu118

# ------------------------------------------------------------------------------
# Install pytorch3d separately
#
# NOTE:
# This is intentionally isolated because it is slow and fragile.
# ------------------------------------------------------------------------------
RUN pip3 install \
    git+https://github.com/facebookresearch/pytorch3d

# ------------------------------------------------------------------------------
# Optional research packages
# ------------------------------------------------------------------------------
# RUN pip3 install \
#     git+https://github.com/nerfstudio-project/nerfacc \
#     git+https://github.com/nerfstudio-project/gsplat/

# RUN pip3 install \
#     git+https://github.com/rahul-goel/fused-ssim@328dc9836f513d00c4b5bc38fe30478b4435cbb5 \
#     git+https://github.com/fraunhoferhhi/PLAS/ \
#     git+https://github.com/camenduru/simple-knn \
#     git+https://github.com/cocodataset/panopticapi.git \
#     git+https://github.com/facebookresearch/detectron2.git


# ==============================================================================
# STAGE 2: Robotics layer
# ==============================================================================
FROM base-ai AS base-robotics

RUN apt-get update && apt-get install -y \
    software-properties-common && \
    add-apt-repository universe

# ------------------------------------------------------------------------------
# Install ROS 2 apt source
# ------------------------------------------------------------------------------
RUN export ROS_APT_SOURCE_VERSION=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | grep -F "tag_name" | awk -F\" '{print $4}') && \
    curl -L -o /tmp/ros2-apt-source.deb \
    "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.$(. /etc/os-release && echo ${UBUNTU_CODENAME:-${VERSION_CODENAME}})_all.deb" && \
    dpkg -i /tmp/ros2-apt-source.deb && \
    rm /tmp/ros2-apt-source.deb

# ------------------------------------------------------------------------------
# Install ROS 2
# ------------------------------------------------------------------------------
RUN apt-get update && \
    apt-get upgrade -y && \
    apt-get install -y \
    ros-dev-tools \
    ros-humble-desktop \
    ros-humble-foxglove-bridge \
    ros-humble-rmw-zenoh-cpp

# ------------------------------------------------------------------------------
# ROS environment
# ------------------------------------------------------------------------------
RUN echo "source /opt/ros/humble/setup.bash" >> /etc/bash.bashrc


# ==============================================================================
# STAGE 3: Runtime image
# ==============================================================================
FROM base-robotics AS runtime

ARG USER_ID
ARG GROUP_ID
ARG USER_NAME

# ------------------------------------------------------------------------------
# Create user
# ------------------------------------------------------------------------------
RUN groupadd -g ${GROUP_ID} ${USER_NAME} && \
    useradd -u ${USER_ID} -g ${GROUP_ID} -m -s /bin/bash ${USER_NAME} && \
    echo "${USER_NAME} ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers

RUN apt-get update && apt-get install -y --no-install-recommends \
    sudo \
    curl && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

# ------------------------------------------------------------------------------
# Workspace
# ------------------------------------------------------------------------------
WORKDIR /farm

RUN chown -R ${USER_NAME}:${USER_NAME} /farm

USER ${USER_NAME}

# ------------------------------------------------------------------------------
# Exposed ports
# ------------------------------------------------------------------------------
EXPOSE 8080 8500 8765

CMD ["/bin/bash"]