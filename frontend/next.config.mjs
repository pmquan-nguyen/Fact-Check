/** Static export: `npm run build` writes frontend/out, which the FastAPI server serves at /.
 *  `npm run dev` runs on :3000 and calls the API on :8000 (NEXT_PUBLIC_API_URL). */
const nextConfig = {
  output: "export",
  trailingSlash: true,
  images: { unoptimized: true },
};
export default nextConfig;
