import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  // Not Vite's default "assets": the API already serves generated overlays at
  // /assets/{filename}, and in the hosted demo the API serves this build too,
  // so the two would collide and the bundle would 404.
  build: { assetsDir: 'static' },
})
