# Kinova Gen3 Lite & RealSense Setup Guide

A step-by-step setup and execution workflow for configuring the lab workstation, building dependencies, and running the multi-view capture pipeline on the Kinova Gen3 Lite with an Intel RealSense camera.

---

## 1. Lab Workstation Login Setup

1. While logged into `rbeadmin`, open a terminal and initiate an SSH session to register your WPI credentials on the machine:
   ```bash
   ssh <username>@linux.wpi.edu
   ```
2. Type `yes` when prompted to accept the host certificate.
3. Exit the SSH session to return to `rbeadmin`:
   ```bash
   exit
   ```
4. **Log out** of `rbeadmin` and **restart** the computer.
5. Log in using your **WPI username**.

---

## 2. Repository & ROS 2 Interface Setup

1. Clone the repository into your home directory (`~`):
   ```bash
   cd ~
   git clone <repository-url>
   ```
2. Navigate to the `interfaces` directory, source your ROS 2 installation, and source the workspace overlay:
   ```bash
   cd ~/interfaces
   source /opt/ros/<ros-distro>/setup.bash
   source install/setup.bash
   ```
3. Verify that the custom service interfaces are properly recognized:
   ```bash
   python3 -c "from common_interfaces_merlab.srv import SendPose; print('ok')"
   ```
   > **Expected Output:** `ok`

---

## 3. Environment Verification

Run the following commands to inspect your `.bashrc` configuration, active ROS 2 environment variables, and Kortex MoveIt package path:

```bash
grep -nE 'ROS_|RMW_|setup.bash' ~/.bashrc
env | grep -E '^(ROS_DOMAIN_ID|ROS_AUTOMATIC_DISCOVERY_RANGE|RMW_IMPLEMENTATION)='
ros2 pkg prefix kinova_gen3_lite_moveit_config
```

**Expected Output:**
```text
ROS_DOMAIN_ID=42
ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
/opt/ros2_kortex_ws/install/kinova_gen3_lite_moveit_config
```

---

## 4. Build `pcl_python_merlab`

1. Navigate to the build directory, clean previous build artifacts, and compile the package:
   ```bash
   cd ~/pcl_python_merlab_build/
   rm -rf build/
   cmake -S . -B build
   cmake --build build -j4
   ```

2. Verify the Python bindings and NumPy compatibility:
   ```bash
   python3 -c "import numpy; print(numpy.__version__)"              # Must be 1.x
   python3 -c "import pcl_python_merlab as p; print(p.pcl_version)" # Expected: 1.14.0
   ```

> **Troubleshooting:** If `pcl_python_merlab` fails to import outside the build folder, copy the compiled shared object into the project directory:
> ```bash
> cp build/pcl_python_merlab*.so ~/rbe_vbm_test/
> ```

---

## 5. Hand-Eye Calibration

> **Note:** Ensure your hand-eye calibration transform (`end_effector_link` -> `camera_link`) is up to date before running the capture pipeline. *(See the alternative static transform command in Step 6 if launching components manually).*

---

## 6. Running the Multi-View Capture Pipeline

Open **four separate terminals** (ensure ROS 2 is sourced in each) and run the following commands in order:

### Terminal 1 — Robot Bringup
Navigate to the test directory and launch the robot driver and static transforms:
```bash
cd ~/rbe_vbm_test/
ros2 launch bringup_robot.launch.py
```

<details>
<summary><b>Alternative Manual Bringup</b> (Click to expand)</summary>

If not using `bringup_robot.launch.py`, launch the MoveIt driver and static transform publisher separately:
```bash
# 1. Launch Kinova Gen3 Lite driver
ros2 launch kinova_gen3_lite_moveit_config robot.launch.py robot_ip:=192.168.1.10

# 2. Publish calibrated hand-eye transform (run in a separate terminal)
ros2 run tf2_ros static_transform_publisher \
  --x -0.05996 --y 0.01561 --z 0.04815 \
  --qx -0.003040 --qy -0.703660 --qz -0.015836 --qw 0.710354 \
  --frame-id end_effector_link --child-frame-id camera_link
```
</details>

### Terminal 2 — RealSense Camera
Launch the RealSense node with depth alignment, point cloud generation, and post-processing filters enabled:
```bash
ros2 launch realsense2_camera rs_launch.py \
  align_depth.enable:=true \
  decimation_filter.enable:=true \
  spatial_filter.enable:=true \
  temporal_filter.enable:=true \
  hole_filling_filter.enable:=true \
  pointcloud.enable:=true
```

### Terminal 3 — Capture Views
```bash
cd ~/rbe_vbm_test/
python3 capture_views.py
```

### Terminal 4 — Merge Views
```bash
cd ~/rbe_vbm_test/
python3 merge_views.py
```

