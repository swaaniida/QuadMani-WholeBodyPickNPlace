# RealSense Windows 원본 백업

2026-12-28에 백업한 Windows 배포 폴더입니다. 원본 소스와 CAD, RGB-D·마스크·파지 결과, 예제 및 배포 ZIP을 포함합니다. `.venv`와 `__pycache__`는 새 환경에서 생성합니다. `archives.json`에 ZIP별 SHA-256, `windows-snapshot-sha256.json`에 원본 파일별 SHA-256이 있습니다.

Git LFS와 Python 3.11이 설치된 PowerShell에서 저장소를 복제하고 이 경로의 ZIP을 받습니다.

```powershell
git lfs install
git clone --filter=blob:none --sparse https://github.com/swaaniida/QuadMani-WholeBodyPickNPlace.git
Set-Location QuadMani-WholeBodyPickNPlace
git sparse-checkout set low-level/grasp-pose/recovery/windows-20261228
git lfs pull --include="low-level/grasp-pose/recovery/windows-20261228/**"
Set-Location low-level/grasp-pose/recovery/windows-20261228
py -3.11 .\restore.py --extract C:\restore\graspgenx-realsense
```

`--extract`를 빼면 ZIP과 원본 파일의 해시만 확인합니다. 복원 경로는 새 디렉터리여야 합니다. 실행 환경과 서버 연결은 [Windows 복구 문서](../../docs/WINDOWS_RECOVERY.md)를 참조하세요.
