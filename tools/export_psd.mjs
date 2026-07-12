import fs from 'node:fs';
import path from 'node:path';
import agPsd from 'ag-psd';
import sharp from 'sharp';

const { writePsdBuffer } = agPsd;

if (process.argv.length !== 3) {
  throw new Error('Usage: node tools/export_psd.mjs <spec.json>');
}

const spec = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));

async function loadImageData(inputPath, grayscale = false) {
  if (grayscale) {
    const { data, info } = await sharp(inputPath)
      .greyscale()
      .removeAlpha()
      .resize(spec.width, spec.height, { fit: 'fill' })
      .raw()
      .toBuffer({ resolveWithObject: true });
    const rgba = new Uint8ClampedArray(info.width * info.height * 4);
    for (let index = 0; index < info.width * info.height; index += 1) {
      const value = data[index * info.channels];
      rgba[index * 4] = value;
      rgba[index * 4 + 1] = value;
      rgba[index * 4 + 2] = value;
      rgba[index * 4 + 3] = 255;
    }
    return { width: info.width, height: info.height, data: rgba };
  }
  const { data, info } = await sharp(inputPath)
    .ensureAlpha()
    .resize(spec.width, spec.height, { fit: 'fill' })
    .raw()
    .toBuffer({ resolveWithObject: true });
  return {
    width: info.width,
    height: info.height,
    data: new Uint8ClampedArray(data),
  };
}

async function loadLayer(layer) {
  const sourcePath = layer.source_path ?? layer.path;
  if (!sourcePath) throw new Error(`Layer ${layer.name} has no source path`);
  const result = {
    name: layer.name,
    left: 0,
    top: 0,
    imageData: await loadImageData(sourcePath),
  };
  if (layer.hidden) result.hidden = true;
  if (layer.opacity !== undefined) result.opacity = layer.opacity;
  if (layer.mask_path) {
    result.mask = {
      top: 0,
      left: 0,
      bottom: spec.height,
      right: spec.width,
      defaultColor: 0,
      disabled: false,
      positionRelativeToLayer: false,
      fromVectorData: false,
      imageData: await loadImageData(layer.mask_path, true),
    };
  }
  return result;
}

const orderedBackToFront = [...spec.layers].sort((a, b) => a.z_index - b.z_index);
let compositeImageData;
if (spec.composite_path) {
  compositeImageData = await loadImageData(spec.composite_path);
} else {
  const { data, info } = await sharp({
    create: {
      width: spec.width,
      height: spec.height,
      channels: 4,
      background: { r: 0, g: 0, b: 0, alpha: 0 },
    },
  })
    .composite(orderedBackToFront.map((layer) => ({ input: layer.path ?? layer.source_path })))
    .raw()
    .toBuffer({ resolveWithObject: true });
  compositeImageData = {
    width: info.width,
    height: info.height,
    data: new Uint8ClampedArray(data),
  };
}

const grouped = new Map();
for (const layer of [...orderedBackToFront].reverse()) {
  if (!grouped.has(layer.group)) {
    grouped.set(layer.group, { hidden: Boolean(layer.group_hidden), children: [] });
  }
  const group = grouped.get(layer.group);
  group.hidden ||= Boolean(layer.group_hidden);
  group.children.push(await loadLayer(layer));
}

const children = [];
for (const [name, group] of grouped) {
  children.push({ name, opened: !group.hidden, hidden: group.hidden, children: group.children });
}
if (spec.reference_path) {
  children.push({
    name: 'REFERENCE',
    opened: false,
    hidden: spec.reference_visible === false,
    children: [
      await loadLayer({
        name: 'original',
        source_path: spec.reference_path,
        opacity: spec.reference_opacity ?? 0.25,
      }),
    ],
  });
}

const psd = {
  width: spec.width,
  height: spec.height,
  imageData: compositeImageData,
  children,
};
const buffer = writePsdBuffer(psd, { generateThumbnail: false });
fs.mkdirSync(path.dirname(spec.output), { recursive: true });
fs.writeFileSync(spec.output, Buffer.from(buffer));
