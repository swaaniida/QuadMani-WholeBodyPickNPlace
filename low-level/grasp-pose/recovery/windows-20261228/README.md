# RealSense Windows 원본 백업

2026-12-28에 백업한 Windows 배포 폴더입니다. 원본 소스와 CAD, RGB-D·마스크·파지 결과, 예제 및 배포 ZIP을 포함합니다. `.venv`와 `__pycache__`는 새 환경에서 생성합니다. `archives.json`에 ZIP별 SHA-256, `windows-snapshot-sha256.json`에 원본 파일별 SHA-256이 있습니다.

Python 3.11이 설치된 Windows에서 빈 다운로드 폴더를 열고 아래 명령을 실행합니다. ZIP은 GitHub의 공개 Git LFS 다운로드 주소에서 직접 받습니다.

```powershell
$repo = 'swaaniida/QuadMani-WholeBodyPickNPlace'
$commit = '792d9b77d3261e17063f90cadca59afc958e18b4'
$path = 'low-level/grasp-pose/recovery/windows-20261228'
foreach ($name in @('archives.json', 'windows-snapshot-sha256.json', 'restore.py')) {
    curl.exe --fail --location --retry 3 --output $name "https://raw.githubusercontent.com/$repo/$commit/$path/$name"
    if ($LASTEXITCODE) { throw "Download failed: $name" }
}
$archives = Get-Content -Raw archives.json | ConvertFrom-Json
foreach ($name in $archives.PSObject.Properties.Name) {
    curl.exe --fail --location --retry 3 --output $name "https://media.githubusercontent.com/media/$repo/$commit/$path/$name"
    if ($LASTEXITCODE) { throw "Download failed: $name" }
}
py -3.11 .\restore.py --extract C:\restore\graspgenx-realsense
```

`--extract`를 빼면 ZIP과 원본 파일의 해시만 확인합니다. 복원 경로는 새 디렉터리여야 합니다. 실행 환경과 서버 연결은 [Windows 복구 문서](../../docs/WINDOWS_RECOVERY.md)를 참조하세요.
