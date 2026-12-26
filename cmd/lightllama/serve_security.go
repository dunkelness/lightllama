package main

// serve browser/SSRF security: secure by default, explicit opt-in.
//
// The serve API has no authentication (Ollama-compatible, dummy API
// keys), so the browser is the trust boundary: any website a user
// visits could otherwise POST to http://127.0.0.1:11434 (simple
// requests need no preflight), read answers through reflected CORS,
// use Chrome Private Network Access to reach loopback from a public
// origin, DNS-rebind its own hostname onto 127.0.0.1, or name an
// internal URL as the "model" and make the engine fetch it (SSRF:
// LAN services, cloud metadata). Defaults therefore are:
//
//   - CORS: only loopback origins (localhost / *.localhost /
//     127.0.0.0/8 / ::1, any port — local web UIs) are reflected.
//     A request carrying a non-allowed Origin is rejected 403
//     before the handler, not merely denied CORS headers: denying
//     headers still lets a simple cross-site POST run a generation
//     or trigger a model fetch. No Origin (curl, agents, SDKs) is
//     not a browser request and passes with no CORS headers.
//     Opt-in: LIGHTLLAMA_SERVE_ORIGINS=https://ui.example[,…]
//     (OLLAMA_ORIGINS honoured as fallback); "*" allows any origin
//     and must be typed explicitly. "null" (file://, sandboxed
//     frames) is allowed only when listed explicitly.
//   - Private Network Access: Access-Control-Allow-Private-Network
//     is NEVER sent by default, even for an allowed origin.
//     Opt-in: LIGHTLLAMA_SERVE_ALLOW_PRIVATE_NETWORK=1 (and the
//     origin must still be allowed above).
//   - Host (DNS rebinding): browser requests (Origin or
//     Sec-Fetch-* present) must carry a loopback Host. A rebound
//     attacker hostname is rejected even if its Origin somehow
//     passed. Non-browser clients can set any Host they like, so
//     Host alone is not a boundary for them; but once the operator
//     sets LIGHTLLAMA_SERVE_ALLOWED_HOSTS=host[,host:port,*.lan,*]
//     the allowlist (loopback always included) is enforced for
//     every request — that is the opt-in for LAN exposure, together
//     with LIGHTLLAMA_SERVE_ORIGINS for a LAN/public web UI.
//   - SSRF via model URL: an ad-hoc direct .gguf URL named by an
//     API client (model="https://…/x.gguf") must be https on port
//     443 and resolve ONLY to public addresses. Loopback, private,
//     link-local (incl. 169.254.169.254 metadata), CGNAT,
//     documentation/benchmark/reserved ranges, *.local/*.internal/
//     single-label names, non-canonical IP spellings
//     (2130706433, 0x7f000001, 0177.0.0.1) and mixed public+private
//     DNS answers are rejected before any fetch; DNS failure fails
//     closed. Opt-in: LIGHTLLAMA_SERVE_ALLOW_PRIVATE_URLS=1 allows
//     internal/http model URLs (a LAN model server you operate).
//     Models the operator already pulled/registered (registry,
//     aliases) and Hugging Face specs (fixed public host) are not
//     re-judged: registering them was the operator's own opt-in.
//
// Residual, outside serve*.go: the CDN fetcher (loader.go/main.go)
// follows redirects and re-resolves DNS at dial time, so a public
// URL that redirects to, or rebinds onto, a private address is not
// stopped here. Closing that needs a dial-time guard in the
// fetcher; this layer stops every URL that is internal on its face
// or in its DNS answer at request time.

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"
)

// --- env opt-ins -----------------------------------------------------------

func serveEnvOptIn(name string) bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv(name))) {
	case "1", "true", "yes", "on":
		return true
	}
	return false // anything else, including garbage, is off: fail closed
}

func serveEnvList(names ...string) (entries []string, set bool) {
	for _, name := range names {
		if v, ok := os.LookupEnv(name); ok && strings.TrimSpace(v) != "" {
			for _, e := range strings.Split(v, ",") {
				if e = strings.TrimSpace(e); e != "" {
					entries = append(entries, e)
				}
			}
			return entries, true
		}
	}
	return nil, false
}

// --- origin / host primitives ----------------------------------------------

func isLoopbackHostname(host string) bool {
	host = strings.ToLower(strings.TrimSuffix(strings.TrimSpace(host), "."))
	if host == "localhost" || strings.HasSuffix(host, ".localhost") {
		return true
	}
	if i := strings.Index(host, "%"); i >= 0 { // zone, e.g. fe80::1%eth0 (not loopback anyway)
		host = host[:i]
	}
	if addr, err := netip.ParseAddr(host); err == nil {
		addr = addr.Unmap()
		return addr.IsLoopback() || addr.IsUnspecified()
	}
	return false
}

// normalizeOrigin canonicalises a serialized Origin (or an allowlist
// entry) to scheme://host[:port]; ok=false for anything a browser
// would never send or an operator should not list.
func normalizeOrigin(raw string) (string, bool) {
	raw = strings.TrimSpace(raw)
	if raw == "null" {
		return "null", true
	}
	u, err := url.Parse(raw)
	if err != nil || u.User != nil || u.RawQuery != "" || u.Fragment != "" {
		return "", false
	}
	if strings.ToLower(u.Scheme) == "file" && u.Host == "" {
		return "file://", true
	}
	if u.Host == "" {
		return "", false
	}
	scheme := strings.ToLower(u.Scheme)
	if scheme != "http" && scheme != "https" && scheme != "tauri" &&
		scheme != "app" && scheme != "file" && scheme != "vscode-webview" &&
		scheme != "vscode-file" && scheme != "chrome-extension" {
		return "", false
	}
	if u.Path != "" && u.Path != "/" {
		return "", false
	}
	host := strings.ToLower(strings.TrimSuffix(u.Hostname(), "."))
	if host == "" || strings.ContainsAny(host, " \t") {
		return "", false
	}
	port := u.Port()
	if port != "" {
		n, err := strconv.Atoi(port)
		if err != nil || n < 1 || n > 65535 {
			return "", false
		}
		if (scheme == "http" && n == 80) || (scheme == "https" && n == 443) {
			port = "" // default port: same origin with or without it
		} else {
			port = strconv.Itoa(n)
		}
	}
	if strings.Contains(host, ":") { // IPv6 literal
		host = "[" + host + "]"
	}
	if port != "" {
		return scheme + "://" + host + ":" + port, true
	}
	return scheme + "://" + host, true
}

func originHostname(normalized string) string {
	u, err := url.Parse(normalized)
	if err != nil {
		return ""
	}
	return u.Hostname()
}

// serveOriginAllowed reports whether origin may read responses (and
// make non-simple requests). Loopback origins always may; anything
// else needs the explicit operator allowlist.
func serveOriginAllowed(origin string) bool {
	normalized, ok := normalizeOrigin(origin)
	if !ok {
		return false
	}
	if normalized == "tauri://localhost" ||
		strings.HasPrefix(normalized, "app://") ||
		strings.HasPrefix(normalized, "file://") ||
		strings.HasPrefix(normalized, "vscode-webview://") ||
		strings.HasPrefix(normalized, "vscode-file://") ||
		normalized != "null" && isLoopbackHostname(originHostname(normalized)) ||
		originHostname(normalized) == "tauri.localhost" {
		return true
	}
	entries, _ := serveEnvList("LIGHTLLAMA_SERVE_ORIGINS", "OLLAMA_ORIGINS")
	for _, e := range entries {
		if e == "*" {
			return true
		}
		if strings.HasSuffix(e, "://*") &&
			strings.HasPrefix(normalized, strings.TrimSuffix(e, "*")) {
			return true
		}
		if listed, ok := normalizeOrigin(e); ok && listed == normalized {
			return true
		}
	}
	return false
}

// splitHostHeader parses a Host header / allowlist entry into
// hostname and port (port "" when absent).
func splitHostHeader(raw string) (host, port string, ok bool) {
	raw = strings.TrimSpace(raw)
	if raw == "" || strings.ContainsAny(raw, " \t/\\") {
		return "", "", false
	}
	if h, p, err := net.SplitHostPort(raw); err == nil {
		if p != "" {
			if n, err := strconv.Atoi(p); err != nil || n < 0 || n > 65535 {
				return "", "", false
			}
		}
		host, port = h, p
	} else {
		host = strings.TrimSuffix(strings.TrimPrefix(raw, "["), "]")
		if strings.Contains(host, ":") {
			if _, err := netip.ParseAddr(host); err != nil {
				return "", "", false // colon garbage, not a bare IPv6
			}
		}
	}
	host = strings.ToLower(strings.TrimSuffix(host, "."))
	if i := strings.Index(host, "%"); i >= 0 {
		host = host[:i]
	}
	return host, port, host != ""
}

// serveHostAllowed: loopback always; otherwise the operator's
// LIGHTLLAMA_SERVE_ALLOWED_HOSTS entries (host, host:port, *.suffix,
// or "*" for any). An entry without a port matches any port.
func serveHostAllowed(hostHeader string) bool {
	host, port, ok := splitHostHeader(hostHeader)
	if !ok {
		return false
	}
	if isLoopbackHostname(host) {
		return true
	}
	entries, _ := serveEnvList("LIGHTLLAMA_SERVE_ALLOWED_HOSTS")
	for _, e := range entries {
		if e == "*" {
			return true
		}
		// Accept a pasted URL as an entry; only its host[:port] counts.
		if strings.Contains(e, "://") {
			if u, err := url.Parse(e); err == nil {
				e = u.Host
			}
		}
		if strings.HasPrefix(e, "*.") {
			suffix := strings.ToLower(strings.TrimSuffix(e[1:], ".")) // ".lan"
			if strings.HasSuffix(host, suffix) && len(host) > len(suffix) {
				return true
			}
			continue
		}
		eh, ep, ok := splitHostHeader(e)
		if ok && eh == host && (ep == "" || ep == port) {
			return true
		}
	}
	return false
}

// --- middleware --------------------------------------------------------------

// corsMiddleware is the historical name; the policy is the full
// browser boundary described at the top of this file.
func corsMiddleware(next http.Handler) http.Handler {
	return serveSecurityMiddleware(next)
}

func serveSecurityMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Identity for ps/doctor/DSH diagnosis: distinguishes this
		// daemon from Ollama on the same port. Not a credential.
		w.Header().Set("X-LightLlama-Version", buildVersion())
		origins := r.Header.Values("Origin")
		origin := ""
		if len(origins) == 1 {
			origin = strings.TrimSpace(origins[0])
		}
		browserLike := len(origins) > 0 ||
			r.Header.Get("Sec-Fetch-Site") != "" || r.Header.Get("Sec-Fetch-Mode") != ""
		_, hostsSet := serveEnvList("LIGHTLLAMA_SERVE_ALLOWED_HOSTS")

		// Host first: a rebound hostname must not reach the handler
		// whatever Origin it claims. Enforced for browser requests
		// always, and for every request once the operator named an
		// allowlist (LAN exposure is then an explicit policy).
		if browserLike || hostsSet {
			if !serveHostAllowed(r.Host) {
				writeAPIError(w, r, http.StatusForbidden, "forbidden_host",
					fmt.Sprintf("host %q is not allowed (DNS-rebinding guard); serve on loopback, or opt in with LIGHTLLAMA_SERVE_ALLOWED_HOSTS=%s", r.Host, hostHint(r.Host)))
				return
			}
		}

		if len(origins) == 0 {
			next.ServeHTTP(w, r) // curl / agent / SDK: not a browser
			return
		}
		normalized, valid := normalizeOrigin(origin)
		if len(origins) != 1 || !valid || !serveOriginAllowed(origin) {
			writeAPIError(w, r, http.StatusForbidden, "forbidden_origin",
				fmt.Sprintf("origin %q is not allowed; only loopback web UIs may call this API by default, opt in with LIGHTLLAMA_SERVE_ORIGINS=%s", origin, originHint(origin)))
			return
		}

		w.Header().Add("Vary", "Origin")
		w.Header().Set("Access-Control-Allow-Origin", normalized)
		w.Header().Set("Access-Control-Expose-Headers",
			"Retry-After, X-LightLlama-Embedding, X-LightLlama-Embedding-Fallback")

		preflight := r.Method == http.MethodOptions &&
			r.Header.Get("Access-Control-Request-Method") != ""
		if !preflight {
			next.ServeHTTP(w, r)
			return
		}
		w.Header().Add("Vary", "Access-Control-Request-Headers")
		w.Header().Add("Vary", "Access-Control-Request-Private-Network")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers",
			sanitizeRequestedHeaders(r.Header.Get("Access-Control-Request-Headers")))
		w.Header().Set("Access-Control-Max-Age", "600")
		// Private Network Access is a separate, explicit opt-in: an
		// allowed public origin still may not reach loopback/LAN
		// until the operator says so.
		if serveEnvOptIn("LIGHTLLAMA_SERVE_ALLOW_PRIVATE_NETWORK") &&
			strings.EqualFold(r.Header.Get("Access-Control-Request-Private-Network"), "true") {
			w.Header().Set("Access-Control-Allow-Private-Network", "true")
		}
		w.WriteHeader(http.StatusNoContent)
	})
}

func hostHint(hostHeader string) string {
	if host, _, ok := splitHostHeader(hostHeader); ok {
		return host
	}
	return "<host>"
}

func originHint(origin string) string {
	if normalized, ok := normalizeOrigin(origin); ok {
		return normalized
	}
	return "<origin>"
}

// sanitizeRequestedHeaders echoes only well-formed header names from
// a preflight (bounded count/length); anything else falls back to
// the headers agent clients actually send.
func sanitizeRequestedHeaders(raw string) string {
	var kept []string
	for _, h := range strings.Split(raw, ",") {
		h = strings.TrimSpace(h)
		if h == "" || len(h) > 64 || len(kept) >= 32 {
			continue
		}
		valid := true
		for _, c := range h {
			if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '-' || c == '_') {
				valid = false
				break
			}
		}
		if valid {
			kept = append(kept, h)
		}
	}
	if len(kept) == 0 {
		return "Authorization, Content-Type"
	}
	return strings.Join(kept, ", ")
}

// --- SSRF: ad-hoc model URLs -------------------------------------------------

// serveLookupIP resolves a model-URL hostname; a var so tests stub
// DNS instead of touching the network.
var serveLookupIP = func(ctx context.Context, host string) ([]netip.Addr, error) {
	addrs, err := net.DefaultResolver.LookupIPAddr(ctx, host)
	if err != nil {
		return nil, err
	}
	out := make([]netip.Addr, 0, len(addrs))
	for _, a := range addrs {
		if addr, ok := netip.AddrFromSlice(a.IP); ok {
			out = append(out, addr.Unmap())
		}
	}
	return out, nil
}

// nonPublicPrefixes are ranges netip's IsPrivate/IsLoopback do not
// cover but that must never be fetched on a client's say-so:
// documentation, benchmarking, reserved, NAT64/6to4/Teredo (which
// embed an IPv4 target), and friends.
var nonPublicPrefixes = func() []netip.Prefix {
	var out []netip.Prefix
	for _, s := range []string{
		"0.0.0.0/8", "100.64.0.0/10", "192.0.0.0/24", "192.0.2.0/24", "192.88.99.0/24",
		"198.18.0.0/15", "198.51.100.0/24", "203.0.113.0/24", "240.0.0.0/4",
		"::/128", "64:ff9b::/96", "64:ff9b:1::/48", "100::/64",
		"2001::/32", "2001:db8::/32", "2002::/16", "fec0::/10",
	} {
		out = append(out, netip.MustParsePrefix(s))
	}
	return out
}()

func isPublicAddr(addr netip.Addr) bool {
	addr = addr.Unmap()
	if !addr.IsValid() || addr.IsLoopback() || addr.IsPrivate() ||
		addr.IsLinkLocalUnicast() || addr.IsLinkLocalMulticast() ||
		addr.IsMulticast() || addr.IsUnspecified() || addr.IsInterfaceLocalMulticast() {
		return false
	}
	for _, p := range nonPublicPrefixes {
		if p.Contains(addr) {
			return false
		}
	}
	return true
}

var internalNameSuffixes = []string{
	".localhost", ".local", ".internal", ".intranet", ".lan",
	".home", ".corp", ".home.arpa",
}

// looksLikeEncodedIP catches inet_aton spellings (2130706433,
// 0x7f000001, 0177.0.0.1, 127.1) that some resolvers accept as
// loopback while netip.ParseAddr rejects them as names.
func looksLikeEncodedIP(host string) bool {
	if strings.HasPrefix(host, "0x") {
		return true
	}
	numeric := true
	for _, c := range host {
		if !(c >= '0' && c <= '9' || c == '.') {
			numeric = false
			break
		}
	}
	return numeric // all digits/dots but not a canonical IPv4 (checked before)
}

// guardServeModelURL vets an ad-hoc direct model URL named by an API
// client. See the file header for the policy and the opt-in.
func guardServeModelURL(raw string) error {
	if serveEnvOptIn("LIGHTLLAMA_SERVE_ALLOW_PRIVATE_URLS") {
		return nil
	}
	reject := func(why string) error {
		return fmt.Errorf("model URL %q rejected: %s; internal model URLs are off by default, opt in with LIGHTLLAMA_SERVE_ALLOW_PRIVATE_URLS=1", raw, why)
	}
	u, err := url.Parse(raw)
	if err != nil || u.Host == "" {
		return reject("unparseable URL")
	}
	if !strings.EqualFold(u.Scheme, "https") {
		return reject("scheme is not https")
	}
	if port := u.Port(); port != "" && port != "443" {
		return reject("port is not 443")
	}
	host := strings.ToLower(strings.TrimSuffix(u.Hostname(), "."))
	if host == "" {
		return reject("missing host")
	}
	if isLoopbackHostname(host) {
		return reject("loopback host")
	}
	for _, suffix := range internalNameSuffixes {
		if strings.HasSuffix(host, suffix) {
			return reject("internal hostname")
		}
	}
	if addr, err := netip.ParseAddr(host); err == nil {
		if !isPublicAddr(addr) {
			return reject("non-public IP address")
		}
		return nil
	}
	if looksLikeEncodedIP(host) {
		return reject("non-canonical IP spelling")
	}
	if !strings.Contains(host, ".") {
		return reject("single-label (intranet) hostname")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	addrs, err := serveLookupIP(ctx, host)
	if err != nil || len(addrs) == 0 {
		return reject("hostname does not resolve (failing closed)")
	}
	for _, addr := range addrs {
		if !isPublicAddr(addr) {
			return reject("hostname resolves to a non-public address")
		}
	}
	return nil
}

// resolveServeModel is resolve() plus the SSRF guard for ad-hoc
// direct URLs. Registry/alias models were the operator's own choice
// (pull/register) and Hugging Face specs name a fixed public host;
// only a URL an API client invents on the spot is vetted.
func resolveServeModel(name string) (Model, error) {
	trimmed := strings.TrimSpace(name)
	if _, ok := aliases[trimmed]; ok {
		return resolve(name)
	}
	if _, ok := loadRegistry()[trimmed]; ok {
		return resolve(name)
	}
	m, err := resolve(name)
	if err != nil {
		return Model{}, err
	}
	if m.URL != "" {
		if err := guardServeModelURL(m.URL); err != nil {
			return Model{}, err
		}
	}
	return m, nil
}
