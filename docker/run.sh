#!/bin/bash

CONTAINER_NAME=ros2_camera_lidar_fusion_l2i

# Check if container is running
isRunning=$(docker ps -f name=${CONTAINER_NAME} --format '{{.Names}}' | grep -c ${CONTAINER_NAME})

if [ $isRunning -eq 0 ]; then
    echo "[INFO] Starting ${CONTAINER_NAME} container..."
    export DISPLAY=:0
    xhost +local:docker

    # Remove old stopped container if exists
    docker rm -f ${CONTAINER_NAME} >/dev/null 2>&1

    # Run container
    docker run \
        --name ${CONTAINER_NAME} \
        -it \
        --runtime=nvidia \
        --gpus all \
        --privileged \
        --network=host \
        --ipc=host \
        --pid=host \
        --env="DISPLAY=$DISPLAY" \
        --env="QT_X11_NO_MITSHM=1" \
        -e NVIDIA_DRIVER_CAPABILITIES=all \
        -e ROS_DOMAIN_ID=0 \
        --shm-size=8g \
        --ulimit memlock=-1 \
        --ulimit stack=67108864 \
        -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
        -v /tmp/argus_socket:/tmp/argus_socket \
        -v /etc/enctune.conf:/etc/enctune.conf \
        -v /etc/nv_tegra_release:/etc/nv_tegra_release \
        -v /var/run/dbus:/var/run/dbus \
        -v /var/run/avahi-daemon/socket:/var/run/avahi-daemon/socket \
        -v /home/vnexia/ros-docker/src:/ros2_ws/src \
        --device /dev/video0 \
        -w /ros2_ws \
        ros2_camera_lidar_fusion_l2i \
        bash

else
    echo "[INFO] ${CONTAINER_NAME} is already running. Attaching..."
    docker exec -it ${CONTAINER_NAME} /bin/bash
fi
