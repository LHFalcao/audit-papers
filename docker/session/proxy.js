// The only way out of a session's network. Started in its own container, which stands on
// two networks: the session's closed one and Docker's default one.
//
//   port 3128   an HTTP proxy that answers CONNECT only, and only for the host:port pairs
//               listed in ALLOW (comma-separated). Everything else gets 403.
//   LISTEN      the port of the proxy, 3128 when unset. The runner never sets it and expects
//               3128 (container.PROXY_PORT).
//   FORWARD     "port=host:port,..." : plain TCP forwards, for the session service on the
//               host. The session calls http://<this container>:<port>.
//
// One line per decision goes to standard output; the runner keeps it with the session.
"use strict";
const net = require("net");

const allow = new Set((process.env.ALLOW || "").split(",").filter(Boolean));
const forwards = (process.env.FORWARD || "").split(",").filter(Boolean);
const HEAD_LIMIT = 16384;

function log() {
  console.log([new Date().toISOString()].concat(Array.from(arguments)).join(" "));
}

function refuse(client, why) {
  log("deny", why);
  client.end("HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n");
}

net.createServer(function (client) {
  let head = Buffer.alloc(0);
  client.on("error", function () {});
  function onData(chunk) {
    head = Buffer.concat([head, chunk]);
    const end = head.indexOf("\r\n\r\n");
    if (end < 0) {
      if (head.length > HEAD_LIMIT) { client.removeListener("data", onData); refuse(client, "head-too-long"); }
      return;
    }
    client.removeListener("data", onData);
    client.pause();
    const line = head.slice(0, end).toString("latin1").split("\r\n")[0];
    const rest = head.slice(end + 4);
    const found = /^CONNECT ([A-Za-z0-9.-]+):(\d{1,5}) HTTP\/1\.[01]$/.exec(line);
    if (!found) { refuse(client, "not-connect"); return; }
    const target = found[1].toLowerCase() + ":" + found[2];
    if (!allow.has(target)) { refuse(client, target); return; }
    const up = net.connect(Number(found[2]), found[1], function () {
      log("allow", target);
      client.write("HTTP/1.1 200 Connection Established\r\n\r\n");
      if (rest.length) { up.write(rest); }
      up.pipe(client);
      client.pipe(up);
      client.resume();
    });
    up.on("error", function (error) {
      log("error", target, error.code || "failed");
      client.end("HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\n\r\n");
    });
    client.on("close", function () { up.destroy(); });
  }
  client.on("data", onData);
}).listen(Number(process.env.LISTEN || 3128), "0.0.0.0", function () { log("proxy", "listening", "allow=" + Array.from(allow).join(",")); });

forwards.forEach(function (entry) {
  const parts = /^(\d{1,5})=([A-Za-z0-9.-]+):(\d{1,5})$/.exec(entry);
  if (!parts) { log("bad-forward", entry); process.exit(2); }
  net.createServer(function (client) {
    const up = net.connect(Number(parts[3]), parts[2]);
    up.on("error", function (error) { log("error", "forward", parts[1], error.code || "failed"); client.destroy(); });
    client.on("error", function () { up.destroy(); });
    client.on("close", function () { up.destroy(); });
    up.pipe(client);
    client.pipe(up);
  }).listen(Number(parts[1]), "0.0.0.0", function () { log("forward", parts[1], "to", parts[2] + ":" + parts[3]); });
});
