import { createReadStream, existsSync, statSync } from 'node:fs'
import { extname, join, normalize, resolve } from 'node:path'
import react from '@vitejs/plugin-react'
import { defineConfig, type Plugin } from 'vite'

/** In development, serve the sample patients (local-data/space-samples, not in
 *  git) at /samples, the path the hosted demo's API serves them on. Nothing is
 *  served when the folder is absent, and the sample cards simply don't show. */
function devSamples(): Plugin {
  const dir = resolve(__dirname, '../local-data/space-samples')
  const types: Record<string, string> = { '.json': 'application/json', '.jpg': 'image/jpeg', '.png': 'image/png' }
  return {
    name: 'drishti-dev-samples',
    apply: 'serve',
    configureServer(server) {
      server.middlewares.use('/samples', (req, res, next) => {
        const file = normalize(join(dir, decodeURIComponent((req.url ?? '/').split('?')[0])))
        if (!file.startsWith(dir) || !existsSync(file) || !statSync(file).isFile()) return next()
        res.setHeader('Content-Type', types[extname(file)] ?? 'application/octet-stream')
        createReadStream(file).pipe(res)
      })
    },
  }
}

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), devSamples()],
  // Not Vite's default "assets": the API already serves generated overlays at
  // /assets/{filename}, and in the hosted demo the API serves this build too,
  // so the two would collide and the bundle would 404.
  build: { assetsDir: 'static' },
})
