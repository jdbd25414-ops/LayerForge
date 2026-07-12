# Spine layer taxonomy

## Naming and side convention

Use lowercase hyphenated PSD names. Use `_r` and `-r` for the character's anatomical right side, which appears on the viewer's left in a front-facing pose. Keep stable IDs in the manifest and human-facing hyphen names in the PSD.

## Default hierarchy

| Group | Typical layers from back to front | Pivot guidance |
|---|---|---|
| head | back-hair, neck, face, ear-r, ear-l, front-hair | Neck base for head; hair near crown; ears near attachment |
| body | torso-back, pelvis, torso-front | Torso near waist; pelvis near hip center |
| arms | upper arm, lower arm, hand per side | Shoulder, elbow, wrist respectively |
| legs | thigh, shin, foot per side | Hip, knee, ankle respectively |
| accessories | named object bodies, straps/back pieces, front crossing pieces | Use physical attachment or grip point |

Layer `z_index` increases toward the viewer. Keep back hair and back props below the body; keep front hair, hands holding objects, and front props above the body. When an accessory crosses the body, split it into back/front layers instead of cutting unrelated anatomy into one layer.

## Merge and split rules

- Keep face, eyes, mouth, and brows together in v1 unless the user requests facial animation.
- Split at joints that need independent rotation: shoulder, elbow, wrist, hip, knee, ankle.
- Merge tiny decorative details into their owning clothing layer unless they swing independently.
- Split straps, ribbons, book pages, coat tails, or bags when they cross multiple z-depths.
- Prefer one clean useful layer over several uncertain slivers.
- Target 20–35 layers for a first automated pass: bone-driven body segments plus independently
  moving hair, clothing, and named accessories. Do not expand to battle-production facial and
  effect micro-layers unless explicitly requested.
- Build a character-specific plan before segmentation. Replace generic prop placeholders with
  actual object names and tight prompt boxes; split rigid bodies, straps, ribbons, and held
  objects only where their z-depth or motion differs.
- Use `hole_policy=fill_micro` for solid anatomy, clothing, hair masses, and rigid objects. Use
  `hole_policy=preserve` only for deliberate rings, chains, handles, or other structural openings.
