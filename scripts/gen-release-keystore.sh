#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KEYSTORE_DIR="${BELLBIRD_KEYSTORE_DIR:-$HOME/.bellbird-release}"
KEYSTORE_PATH="$KEYSTORE_DIR/bellbird-release.jks"
MASTER_PROPS="$KEYSTORE_DIR/key.properties"
APP_PROPS="$REPO_ROOT/app/android/key.properties"
KEY_ALIAS="bellbird"

mkdir -p "$KEYSTORE_DIR"
chmod 700 "$KEYSTORE_DIR"

if [[ -f "$KEYSTORE_PATH" && -f "$MASTER_PROPS" ]]; then
    echo "==> Existing Bellbird release keystore found at $KEYSTORE_PATH (idempotent reuse)."
    chmod 600 "$KEYSTORE_PATH" "$MASTER_PROPS"
    cp -f "$MASTER_PROPS" "$APP_PROPS"
    chmod 600 "$APP_PROPS"
    echo "==> Synced $MASTER_PROPS -> $APP_PROPS (gitignored)."
    exit 0
fi

if [[ -f "$KEYSTORE_PATH" && ! -f "$MASTER_PROPS" ]]; then
    echo "ERROR: Keystore exists at $KEYSTORE_PATH but $MASTER_PROPS is missing." >&2
    echo "Refusing to overwrite existing signing key. Restore $MASTER_PROPS manually." >&2
    exit 1
fi

if ! command -v keytool >/dev/null 2>&1; then
    echo "ERROR: 'keytool' not found in PATH. Install JDK 17+ first." >&2
    exit 1
fi

generate_password() {
    if command -v openssl >/dev/null 2>&1; then
        openssl rand -base64 36 | tr -dc 'A-Za-z0-9' | head -c 32
    else
        LC_ALL=C tr -dc 'A-Za-z0-9' </dev/urandom | head -c 32
    fi
}

STORE_PASS="$(generate_password)"
if [[ "${#STORE_PASS}" -lt 24 ]]; then
    echo "ERROR: Failed to generate strong random keystore password." >&2
    exit 1
fi

echo "==> Generating 25-year RSA-4096 Bellbird release keystore at $KEYSTORE_PATH..."
keytool -genkeypair \
    -v \
    -keystore "$KEYSTORE_PATH" \
    -storetype PKCS12 \
    -alias "$KEY_ALIAS" \
    -keyalg RSA \
    -keysize 4096 \
    -validity 9125 \
    -storepass "$STORE_PASS" \
    -keypass "$STORE_PASS" \
    -dname "CN=Bellbird Release, OU=Voice Engineering, O=Bellbird, L=Beijing, ST=Beijing, C=CN"

chmod 600 "$KEYSTORE_PATH"

umask 077
cat > "$MASTER_PROPS" <<EOF
storeFile=$KEYSTORE_PATH
storePassword=$STORE_PASS
keyAlias=$KEY_ALIAS
keyPassword=$STORE_PASS
EOF
chmod 600 "$MASTER_PROPS"

cp -f "$MASTER_PROPS" "$APP_PROPS"
chmod 600 "$APP_PROPS"

echo "==> Release keystore ready:"
echo "    Keystore   : $KEYSTORE_PATH (chmod 600)"
echo "    Properties : $MASTER_PROPS (chmod 600)"
echo "    Gradle link: $APP_PROPS (gitignored)"
echo "    IMPORTANT  : Back up $KEYSTORE_DIR safely outside git!"
