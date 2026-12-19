/**
 * Zero-dependency streaming ZIP writer (STORE method 0) for Node.js runtime.
 *
 * Uses IEEE CRC-32 + UTF-8 filename flag (0x0800) so Unicode metadata/filenames
 * extract cleanly on Windows, macOS, and Linux without external npm packages.
 */

export interface ZipEntryInput {
  name: string;
  data: Uint8Array | Buffer;
  mtime?: Date;
}

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let j = 0; j < 8; j++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

function crc32(data: Uint8Array): number {
  let crc = 0xffffffff;
  for (let i = 0; i < data.length; i++) {
    crc = CRC32_TABLE[(crc ^ data[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function toDosDateTime(date: Date): { dosTime: number; dosDate: number } {
  const year = Math.max(1980, Math.min(2107, date.getFullYear()));
  const month = date.getMonth() + 1;
  const day = date.getDate();
  const hours = date.getHours();
  const minutes = date.getMinutes();
  const seconds = Math.floor(date.getSeconds() / 2);

  const dosTime = ((hours & 0x1f) << 11) | ((minutes & 0x3f) << 5) | (seconds & 0x1f);
  const dosDate = (((year - 1980) & 0x7f) << 9) | ((month & 0x0f) << 5) | (day & 0x1f);
  return { dosTime, dosDate };
}

function normalizeEntryName(raw: string): string {
  return raw.replace(/\\/g, '/').replace(/^\/+/, '');
}

interface CentralDirRecord {
  nameBytes: Buffer;
  crc: number;
  size: number;
  dosTime: number;
  dosDate: number;
  offset: number;
}

export function createZipReadableStream(
  entries: AsyncIterable<ZipEntryInput>,
): ReadableStream<Uint8Array> {
  return new ReadableStream<Uint8Array>({
    async start(controller) {
      const centralRecords: CentralDirRecord[] = [];
      let offset = 0;

      try {
        for await (const entry of entries) {
          const nameBytes = Buffer.from(normalizeEntryName(entry.name), 'utf8');
          const dataBytes = Buffer.isBuffer(entry.data)
            ? entry.data
            : Buffer.from(entry.data.buffer, entry.data.byteOffset, entry.data.byteLength);
          const checksum = crc32(dataBytes);
          const size = dataBytes.length;
          const { dosTime, dosDate } = toDosDateTime(entry.mtime || new Date());

          // Local File Header (30 bytes + filename)
          const localHeader = Buffer.allocUnsafe(30 + nameBytes.length);
          localHeader.writeUInt32LE(0x04034b50, 0); // signature
          localHeader.writeUInt16LE(20, 4); // version needed (2.0)
          localHeader.writeUInt16LE(0x0800, 6); // general purpose bit flag (UTF-8)
          localHeader.writeUInt16LE(0, 8); // compression method: STORE
          localHeader.writeUInt16LE(dosTime, 10);
          localHeader.writeUInt16LE(dosDate, 12);
          localHeader.writeUInt32LE(checksum, 14);
          localHeader.writeUInt32LE(size, 18); // compressed size
          localHeader.writeUInt32LE(size, 22); // uncompressed size
          localHeader.writeUInt16LE(nameBytes.length, 26);
          localHeader.writeUInt16LE(0, 28); // extra field length
          nameBytes.copy(localHeader, 30);

          controller.enqueue(localHeader);
          if (size > 0) {
            controller.enqueue(dataBytes);
          }

          centralRecords.push({
            nameBytes,
            crc: checksum,
            size,
            dosTime,
            dosDate,
            offset,
          });
          offset += localHeader.length + size;
        }

        const centralDirStart = offset;
        let centralDirSize = 0;

        for (const rec of centralRecords) {
          const cdHeader = Buffer.allocUnsafe(46 + rec.nameBytes.length);
          cdHeader.writeUInt32LE(0x02014b50, 0); // central file header signature
          cdHeader.writeUInt16LE(20, 4); // version made by
          cdHeader.writeUInt16LE(20, 6); // version needed
          cdHeader.writeUInt16LE(0x0800, 8); // UTF-8 flag
          cdHeader.writeUInt16LE(0, 10); // STORE
          cdHeader.writeUInt16LE(rec.dosTime, 12);
          cdHeader.writeUInt16LE(rec.dosDate, 14);
          cdHeader.writeUInt32LE(rec.crc, 16);
          cdHeader.writeUInt32LE(rec.size, 20);
          cdHeader.writeUInt32LE(rec.size, 24);
          cdHeader.writeUInt16LE(rec.nameBytes.length, 28);
          cdHeader.writeUInt16LE(0, 30); // extra field length
          cdHeader.writeUInt16LE(0, 32); // file comment length
          cdHeader.writeUInt16LE(0, 34); // disk number start
          cdHeader.writeUInt16LE(0, 36); // internal file attrs
          cdHeader.writeUInt32LE(0, 38); // external file attrs
          cdHeader.writeUInt32LE(rec.offset, 42); // relative offset of local header
          rec.nameBytes.copy(cdHeader, 46);

          controller.enqueue(cdHeader);
          centralDirSize += cdHeader.length;
        }

        // End of Central Directory Record (22 bytes)
        const eocd = Buffer.allocUnsafe(22);
        eocd.writeUInt32LE(0x06054b50, 0); // EOCD signature
        eocd.writeUInt16LE(0, 4); // disk number
        eocd.writeUInt16LE(0, 6); // disk with central dir
        eocd.writeUInt16LE(centralRecords.length, 8);
        eocd.writeUInt16LE(centralRecords.length, 10);
        eocd.writeUInt32LE(centralDirSize, 12);
        eocd.writeUInt32LE(centralDirStart, 16);
        eocd.writeUInt16LE(0, 20); // comment length

        controller.enqueue(eocd);
        controller.close();
      } catch (err) {
        controller.error(err);
      }
    },
  });
}
