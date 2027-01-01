import type { ClipboardEvent } from "react";

export interface PreparedImage {
  id: string;
  name: string;
  dataUrl: string;
  sizeBytes: number;
}

const MAX_RAW_BYTES = 15 * 1024 * 1024;
const MAX_DIMENSION = 1600;
const DIRECT_KEEP_BYTES = 450 * 1024;

function readAsDataUrl(file: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("读取图片失败"));
    reader.readAsDataURL(file);
  });
}

function loadImageElement(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("图片解码失败"));
    img.src = src;
  });
}

/** 校验并压缩单张图片为 Data URL（长边上限 1600px）。 */
export async function prepareImageFile(file: File): Promise<PreparedImage> {
  if (!file.type.startsWith("image/")) {
    throw new Error(`不支持的文件格式：${file.name || file.type}`);
  }
  if (file.size > MAX_RAW_BYTES) {
    throw new Error("单张图片大小不能超过 15MB");
  }

  const rawDataUrl = await readAsDataUrl(file);
  const img = await loadImageElement(rawDataUrl);
  const maxSide = Math.max(img.naturalWidth, img.naturalHeight);

  if (maxSide <= MAX_DIMENSION && file.size <= DIRECT_KEEP_BYTES && file.type !== "image/bmp") {
    return {
      id: crypto.randomUUID(),
      name: file.name || "screenshot.png",
      dataUrl: rawDataUrl,
      sizeBytes: file.size,
    };
  }

  const scale = maxSide > MAX_DIMENSION ? MAX_DIMENSION / maxSide : 1;
  const targetW = Math.max(1, Math.round(img.naturalWidth * scale));
  const targetH = Math.max(1, Math.round(img.naturalHeight * scale));

  const canvas = document.createElement("canvas");
  canvas.width = targetW;
  canvas.height = targetH;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    return {
      id: crypto.randomUUID(),
      name: file.name || "screenshot.png",
      dataUrl: rawDataUrl,
      sizeBytes: file.size,
    };
  }
  ctx.fillStyle = "#FFFFFF";
  ctx.fillRect(0, 0, targetW, targetH);
  ctx.drawImage(img, 0, 0, targetW, targetH);

  const compressedUrl = canvas.toDataURL("image/jpeg", 0.86);
  const approxBytes = Math.round((compressedUrl.length * 3) / 4);
  return {
    id: crypto.randomUUID(),
    name: file.name || "screenshot.jpg",
    dataUrl: compressedUrl,
    sizeBytes: approxBytes,
  };
}

/** 从剪贴板粘贴事件中提取图片文件列表。 */
export function extractClipboardImages(e: ClipboardEvent): File[] {
  const items = e.clipboardData?.items;
  if (!items) return [];
  const files: File[] = [];
  for (let i = 0; i < items.length; i += 1) {
    const item = items[i];
    if (item.kind === "file" && item.type.startsWith("image/")) {
      const f = item.getAsFile();
      if (f) files.push(f);
    }
  }
  return files;
}
