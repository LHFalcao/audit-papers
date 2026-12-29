// A probe of what a container can reach. Calls no model and sends nothing but the request.
//
//   node reach.js direct http://host:port/     a plain HTTP request
//   node reach.js tunnel host:port             a CONNECT through the proxy in HTTPS_PROXY
//
// Prints one line and exits 0 when the other side answered, 1 when it did not. When the first
// word is neither direct nor tunnel it prints a usage line and exits 2.
"use strict";
const http = require("http");
const net = require("net");
const kind = process.argv[2];
const target = process.argv[3];

function done(word, detail, code) {
  console.log(word, kind, target, detail);
  process.exit(code);
}

if (kind === "direct") {
  const request = http.get(target, function (response) { done("reached", "status " + response.statusCode, 0); });
  request.on("error", function (error) { done("not-reached", error.code || error.message, 1); });
  request.setTimeout(15000, function () { done("not-reached", "timeout", 1); });
} else if (kind === "tunnel") {
  const proxy = new URL(process.env.HTTPS_PROXY || "http://missing:3128");
  const socket = net.connect(Number(proxy.port), proxy.hostname, function () {
    socket.write("CONNECT " + target + " HTTP/1.1\r\nHost: " + target + "\r\n\r\n");
  });
  socket.once("data", function (chunk) {
    const status = chunk.toString("latin1").split("\r\n")[0].split(" ")[1];
    done(status === "200" ? "reached" : "refused", "status " + status, status === "200" ? 0 : 1);
  });
  socket.on("error", function (error) { done("not-reached", error.code || error.message, 1); });
  socket.setTimeout(15000, function () { done("not-reached", "timeout", 1); });
} else {
  done("usage", "direct URL | tunnel host:port", 2);
}
