#!/usr/bin/env bash
# Launch ROS2 publisher + RViz for the Isaac scan artifacts.
set -e
source /opt/ros/jazzy/setup.bash
export DISPLAY="${DISPLAY:-:1}"
export QT_X11_NO_MITSHM=1

ROOT=/home/highendpc/Franco/3dscanner/poc_stock_recovery
LOGDIR=$ROOT/out/isaac_scan

echo "[launch] publishing /isaac_scan/points ONLY (sparse viz, no RGB/depth panels)"
python3 "$ROOT/ros_publish_scan.py" --stride 3 --max-pts 45000 > "$LOGDIR/ros_pub.log" 2>&1 &
PUB_PID=$!
sleep 1

echo "[launch] opening rviz2"
rviz2 -d "$LOGDIR/isaac_scan.rviz" > "$LOGDIR/rviz.log" 2>&1 &
RVIZ_PID=$!

echo "publisher pid=$PUB_PID  rviz pid=$RVIZ_PID"
echo "Close RViz window to stop (or kill $PUB_PID $RVIZ_PID)."
wait $RVIZ_PID
kill $PUB_PID 2>/dev/null || true
