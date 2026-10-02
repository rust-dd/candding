import { ImageResponse } from 'next/og';
import { SITE } from '@/lib/site';

export const alt = `${SITE.name} — ${SITE.tagline}`;
export const size = { width: 1200, height: 630 };
export const contentType = 'image/png';

/** Deterministic bar heights so the PNG is byte-identical across builds and social platforms do not re-fetch it. */
function bars(): number[] {
  let seed = 0x2545f491;
  return Array.from({ length: 48 }, () => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return 12 + (seed % 52);
  });
}

/** The four outputs that ship on the first row, the library's traits on the second. */
const CHIP_ROWS = [
  ['Dense', 'Sparse', 'Multi-vector', 'Rerank'],
  ['No ONNX', 'CPU · Metal', 'Golden-tested', 'Rust'],
];

export default function Image() {
  return new ImageResponse(
    (
      <div
        style={{
          width: '100%',
          height: '100%',
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'space-between',
          background: '#0b0b0e',
          backgroundImage: 'radial-gradient(circle at 78% 12%, rgba(255,170,90,0.16), transparent 55%)',
          padding: '72px 76px',
        }}
      >
        <div style={{ display: 'flex', flexDirection: 'column' }}>
          <div style={{ display: 'flex', fontSize: 92, fontWeight: 700, letterSpacing: -3, color: '#fafafa' }}>{SITE.name}</div>
          <div style={{ display: 'flex', marginTop: 14, fontSize: 40, fontWeight: 500, color: '#c9c9d4' }}>{SITE.tagline}</div>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          {CHIP_ROWS.map((row) => (
            <div key={row[0]} style={{ display: 'flex', gap: 12 }}>
              {row.map((chip) => (
                <div
                  key={chip}
                  style={{
                    display: 'flex',
                    padding: '10px 20px',
                    borderRadius: 999,
                    border: '1px solid #2a2a33',
                    background: '#141419',
                    color: '#d4d4de',
                    fontSize: 24,
                  }}
                >
                  {chip}
                </div>
              ))}
            </div>
          ))}
        </div>

        <div style={{ display: 'flex', alignItems: 'flex-end', justifyContent: 'space-between' }}>
          <div style={{ display: 'flex', fontSize: 26, color: '#8b8b98' }}>candding.rust-dd.com</div>
          <div style={{ display: 'flex', fontSize: 26, color: '#8b8b98' }}>Apache-2.0 OR MIT</div>
        </div>

        <div style={{ position: 'absolute', left: 0, bottom: 0, display: 'flex', alignItems: 'flex-end', gap: 6, padding: '0 76px', opacity: 0.35 }}>
          {bars().map((height, i) => (
            <div key={i} style={{ width: 14, height, background: '#ffaa5a', borderRadius: 3 }} />
          ))}
        </div>
      </div>
    ),
    size,
  );
}
