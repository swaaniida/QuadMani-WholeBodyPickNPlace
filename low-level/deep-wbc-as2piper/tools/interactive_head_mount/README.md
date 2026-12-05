# AS2 PiPER · Orin 배치 GUI

프로젝트 루트에서 실행합니다.

```bash
PORT=8766 bash tools/interactive_head_mount/serve.sh
```

VS Code **Ports**에서 8766을 포워딩한 뒤 브라우저에서 엽니다. GUI는 중앙 장착 URDF와 이 프로젝트의 메시를 읽습니다. PiPER의 DAE 시각 모델에는 URDF의 STL 충돌 메시를 대신 표시합니다.

- PiPER와 장착판은 함께 움직이고 Orin은 독립적으로 움직입니다. 두 위치를 같은 화면에서 확인할 수 있습니다.
- 대상을 선택한 뒤 AS2 상판을 클릭하면 장착판 또는 Orin의 밑면 중심을 클릭한 점에 맞춥니다. 드래그로 시점을 돌리고 휠로 확대합니다.
- XYZ를 직접 입력할 수도 있습니다. AS2 `base_link` 기준 미터 단위이며, PiPER는 베이스 링크 원점, Orin은 박스 중심입니다.
- **JSON 저장**은 두 좌표를 내려받습니다. **URDF 저장**은 두 장착 조인트의 위치를 반영한 후보 파일을 내려받습니다. 메시 상대 경로를 유지하려면 내려받은 URDF를 원본과 같은 `as2piper/legged_gym/resources/robots/as2piper/urdf/`에 넣습니다.

정적 배치 미리보기이며, 장착 간섭이나 체결 가능성은 별도 확인이 필요합니다.
