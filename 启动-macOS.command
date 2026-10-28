#!/bin/zsh
cd "$(dirname "$0")" || exit 1
python3 bootstrap.py "$@"
result=$?
if (( result != 0 )); then
  echo '\n启动未完成，请查看上方提示。按回车退出。'
  read -r reply
fi
exit "$result"
