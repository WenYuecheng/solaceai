// Local synthetic SkyWalking gRPC receiver. Never expose this as an OAP service.
const http2 = require('node:http2')
const fs = require('node:fs')
const output = process.argv[2]
const port = Number(process.argv[3] || 21800)
if (!output || !Number.isInteger(port) || port < 1024 || port > 65535) {
  throw new Error('Usage: node sink.cjs NEW_TRACE_FILE [PORT]')
}
const fd = fs.openSync(output, 'wx', 0o600)
const server = http2.createServer()
server.on('stream', (stream, headers) => {
  stream.on('error', () => {})
  stream.on('data', chunk => {
    if (headers[':path']?.includes('TraceSegmentReportService')) fs.writeSync(fd, chunk)
  })
  stream.on('end', () => {
    if (stream.destroyed || stream.closed) return
    stream.respond({ ':status': 200, 'content-type': 'application/grpc' }, { waitForTrailers: true })
    stream.on('wantTrailers', () => stream.sendTrailers({ 'grpc-status': '0' }))
    stream.end(Buffer.alloc(5))
  })
})
server.listen(port, '127.0.0.1', () => console.log('Synthetic receiver listening on 127.0.0.1:' + port))
