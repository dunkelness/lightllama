build:
	CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o lightllama ./cmd/lightllama

release:
	mkdir -p dist
	CGO_ENABLED=0 GOOS=darwin GOARCH=arm64 go build -trimpath -ldflags="-s -w" -o dist/lightllama-darwin-arm64 ./cmd/lightllama
	CGO_ENABLED=0 GOOS=darwin GOARCH=amd64 go build -trimpath -ldflags="-s -w" -o dist/lightllama-darwin-amd64 ./cmd/lightllama
	CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath -ldflags="-s -w" -o dist/lightllama-linux-amd64 ./cmd/lightllama
	CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -trimpath -ldflags="-s -w" -o dist/lightllama-linux-arm64 ./cmd/lightllama
	CGO_ENABLED=0 GOOS=windows GOARCH=amd64 go build -trimpath -ldflags="-s -w" -o dist/lightllama-windows-amd64.exe ./cmd/lightllama
	cd dist && sha256sum lightllama-* > checksums.txt 2>/dev/null || shasum -a 256 lightllama-* > checksums.txt
