#!/usr/bin/env bash
# wsl_docker_check.sh - is the Docker Desktop engine reachable from inside WSL Ubuntu?
for i in $(seq 1 15); do s=$(docker info --format '{{.ServerVersion}}' 2>/dev/null); [ -n "$s" ] && break; sleep 3; done
echo "wsl docker server=$s"
docker run --rm hello-world 2>&1 | grep -m1 "Hello from Docker" || echo "run failed"
docker images 2>/dev/null | head -5
