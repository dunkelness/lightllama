build:
	go build -trimpath -ldflags="-s -w" -o lightllama ./cmd/lightllama

release:
	GOOS=darwin GOARCH=arm64 go build -trimpath -ldflags="-s -w" -o dist/lightllama-darwin-arm64 ./cmd/lightllama
	GOOS=darwin GOARCH=amd64 go build -trimpath -ldflags="-s -w" -o dist/lightllama-darwin-amd64 ./cmd/lightllama
	GOOS=linux GOARCH=amd64 go build -trimpath -ldflags="-s -w" -o dist/lightllama-linux-amd64 ./cmd/lightllama
	GOOS=linux GOARCH=arm64 go build -trimpath -ldflags="-s -w" -o dist/lightllama-linux-arm64 ./cmd/lightllama
	GOOS=windows GOARCH=amd64 go build -trimpath -ldflags="-s -w" -o dist/lightllama-windows-amd64.exe ./cmd/lightllama
