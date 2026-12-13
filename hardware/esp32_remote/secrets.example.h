// Copy this file to secrets.h (same folder) and fill it in.
// secrets.h is gitignored: your Wi-Fi password and Stella's token never get pushed.

#define WIFI_SSID      "your-wifi-name"
#define WIFI_PASSWORD  "your-wifi-password"      // 2.4 GHz network (the ESP32 can't do 5 GHz)

#define STELLA_HOST    "192.168.1.50"            // your PC's address on the Wi-Fi (ipconfig -> IPv4 Address)
#define STELLA_PORT    8770                      // remote.port in config.local.yaml
#define STELLA_TOKEN   "paste-the-token-from-scripts/remote_token.py"   // same as remote.token
