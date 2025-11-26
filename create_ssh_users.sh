#!/usr/bin/env bash
set -Eeuo pipefail

trap 'echo "[error] ${BASH_SOURCE[0]}:${LINENO} - ${BASH_COMMAND}" >&2' ERR

usage() {
  cat <<'EOF'
Usage: create_ssh_users.sh -s servers.txt -u username [options]

Required arguments:
  -s FILE    Path to a file that lists the 16 target servers (one per line).
  -u NAME    Username to create or update on each server.

Optional arguments:
  -p PASS    Password to apply for the user (insecure on shared shells).
  -g LEN     Generate a random password with LEN characters (default: 20).
  -k FILE    SSH private key for the root login (default: ~/.ssh/id_rsa).
  -d         Dry-run mode; show what would happen without changing servers.
  -h         Show this help message and exit.

Notes:
  * The servers file may include blank lines or comments starting with '#'.
  * Root SSH access must be configured to accept the provided key file.
  * When both -p and -g are omitted, you will be prompted securely.
EOF
}

warn() { printf '[warn] %s\n' "$*" >&2; }
info() { printf '[info] %s\n' "$*"; }

servers_file=""
username=""
password=""
ssh_key="$HOME/.ssh/id_rsa"
want_generated_password=false
password_length=20
dry_run=false

while getopts ':s:u:p:k:g:dh' opt; do
  case "$opt" in
    s) servers_file="$OPTARG" ;;
    u) username="$OPTARG" ;;
    p) password="$OPTARG" ;;
    k) ssh_key="$OPTARG" ;;
    g)
      want_generated_password=true
      password_length="$OPTARG"
      ;;
    d) dry_run=true ;;
    h) usage; exit 0 ;;
    :) printf 'Missing argument for -%s\n' "$OPTARG" >&2; usage; exit 1 ;;
    \?) printf 'Unknown option: -%s\n' "$OPTARG" >&2; usage; exit 1 ;;
  esac
 done
shift $((OPTIND - 1))

if [[ -z "$servers_file" || -z "$username" ]]; then
  usage
  exit 1
fi

if [[ ! -f "$servers_file" ]]; then
  printf 'Servers file not found: %s\n' "$servers_file" >&2
  exit 1
fi

if [[ ! -f "$ssh_key" ]]; then
  printf 'SSH key file not found: %s\n' "$ssh_key" >&2
  exit 1
fi

if [[ "$want_generated_password" == true && -n "$password" ]]; then
  printf 'Use either -p or -g, not both.\n' >&2
  exit 1
fi

if [[ -z "$password" && "$want_generated_password" == false ]]; then
  read -r -s -p "Enter password for user '$username': " password
  printf '\n'
  if [[ -z "$password" ]]; then
    printf 'Password cannot be empty.\n' >&2
    exit 1
  fi
fi

if [[ "$want_generated_password" == true ]]; then
  if ! [[ "$password_length" =~ ^[0-9]+$ ]] || (( password_length < 8 )); then
    printf 'Password length must be an integer >= 8.\n' >&2
    exit 1
  fi
  generate_random_password() {
    local length="$1"
    local charset='A-Za-z0-9!@#$%^&*()_+-='
    if command -v openssl >/dev/null 2>&1; then
      openssl rand -base64 64 | tr -dc "$charset" | head -c "$length"
    else
      tr -dc "$charset" < /dev/urandom | head -c "$length"
    fi
  }
  password="$(generate_random_password "$password_length")"
fi

if ! command -v ssh >/dev/null 2>&1; then
  printf 'ssh command not available.\n' >&2
  exit 1
fi

mapfile -t servers < <(
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%%$'\r'}"
    line="${line#${line%%[![:space:]]*}}"
    line="${line%${line##*[![:space:]]}}"
    [[ -z "$line" ]] && continue
    [[ "$line" =~ ^# ]] && continue
    printf '%s\n' "$line"
  done < "$servers_file"
)

if [[ ${#servers[@]} -eq 0 ]]; then
  printf 'No servers found in %s\n' "$servers_file" >&2
  exit 1
fi

if [[ ${#servers[@]} -ne 16 ]]; then
  warn "Expected 16 servers but found ${#servers[@]}. Continuing anyway."
fi

quoted_username=$(printf '%q' "$username")
quoted_password=$(printf '%q' "$password")

ssh_common_opts=(
  -o BatchMode=yes
  -o StrictHostKeyChecking=accept-new
  -o ConnectTimeout=10
)

provision_server() {
  local server="$1"
  info "Processing $server"
  if [[ "$dry_run" == true ]]; then
    info "[dry-run] Would create/update user '$username'"
    return 0
  fi
  if ssh -i "$ssh_key" "${ssh_common_opts[@]}" root@"$server" "USERNAME=$quoted_username PASSWORD=$quoted_password bash -s" <<'REMOTE'
set -Eeuo pipefail
user="$USERNAME"
pass="$PASSWORD"
if id "$user" >/dev/null 2>&1; then
  usermod -s /bin/bash "$user" >/dev/null 2>&1 || true
else
  useradd -m -s /bin/bash "$user"
fi
printf '%s:%s\n' "$user" "$pass" | chpasswd
chage -d 0 "$user" >/dev/null 2>&1 || true
REMOTE
  then
    info "Success on $server"
    return 0
  else
    warn "Failed on $server"
    return 1
  fi
}

successes=()
failures=()
for server in "${servers[@]}"; do
  if provision_server "$server"; then
    successes+=("$server")
  else
    failures+=("$server")
  fi
done

echo
info "Completed: ${#successes[@]} succeeded, ${#failures[@]} failed."
if [[ ${#failures[@]} -gt 0 ]]; then
  printf '[failures] %s\n' "${failures[*]}"
fi

if [[ "$want_generated_password" == true ]]; then
  printf 'Generated password for %s: %s\n' "$username" "$password"
fi
