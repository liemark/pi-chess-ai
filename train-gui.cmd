@echo off
setlocal
set "PI_CHESS_TRAIN_GUI=1"
start "pi chess training" /min "%ComSpec%" /d /c ""%~dp0train.cmd""
