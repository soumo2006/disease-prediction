import { cpSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const root = resolve(import.meta.dirname, "..");
const source = resolve(root, "static");
const output = resolve(root, "dist");
const configuredUrl = process.env.MEDISENSE_API_BASE_URL?.trim().replace(/\/+$/, "");

let apiOrigin;
try {
  const parsedUrl = new URL(configuredUrl);
  if (parsedUrl.protocol !== "https:" || parsedUrl.origin !== configuredUrl) {
    throw new Error();
  }
  apiOrigin = parsedUrl.origin;
} catch {
  throw new Error(
    "Set MEDISENSE_API_BASE_URL to the HTTPS origin of the deployed Render API.",
  );
}

rmSync(output, { recursive: true, force: true });
mkdirSync(output, { recursive: true });
cpSync(source, output, { recursive: true });
writeFileSync(
  resolve(output, "medisense-config.js"),
  `window.MEDISENSE_API_BASE = ${JSON.stringify(apiOrigin)};\n`,
  "utf8",
);

console.log(`Built Vercel frontend for ${new URL(apiOrigin).host}`);
