# 팀원 접근 권한 복구

- 대상: `/data/team/users/suhwan` 아래 일반 연구 프로젝트·모델·보고서·실행 환경.
- 확인한 원인: Codex 실행 셸 기본 `umask 0077`; 일반 작업 산출물까지 파일 600 / 폴더 700으로 생성됨.
- 복구 정책: 일반 파일 664, 기존 실행 파일 775, 디렉터리 2775 이상(기존 권한은 제거하지 않음). 다른 Linux 계정은 읽기/진입 가능하고, vbc 그룹은 쓰기 가능.
- 보호: codex-home 전체, .codex/.ssh/.gnupg 등 인증 디렉터리, 인증·키 파일, .git 메타데이터. 인증 파일 내용은 읽지 않음. 심볼릭 링크를 따라가지 않음.
- 기존 B1 baseline `vbc-legacy`는 기존 지침대로 수정하지 않음.
- chmod 내역 및 실패 경로는 chmod_*.jsonl / latest.json에 기록. 파일 내용·체크포인트·소유권 변경 없음.

일반 작업 시작 시 `umask 0002`를 적용한다. Codex 로그인 보호는 비공개 codex-home 경로 권한으로 유지하며, 일반 연구 프로젝트에 0077을 사용하지 않는다.

root 소유 파일 등 소유자가 달라 수정에 실패한 항목은 root 터미널에서 다음으로 마무리할 수 있다.

```bash
umask 0002
python /data/team/users/suhwan/vbc-as2piper/tools/repair_shared_access.py --apply
```

ACL 라이브러리 검사에서 이 NFS 경로는 POSIX ACL 기능을 지원하지 않았음(ENOTSUP). 실제 파일·디렉터리 mode로 검사/복구한다. 다른 서버·컨테이너의 mount 권한이나 UID mapping은 이 스크립트가 변경하지 않는다.
