/**
 * Pure-TypeScript ONNX Protobuf reader that parses real `.onnx` binary bytes
 * (ModelProto -> GraphProto -> NodeProto / TensorProto / ValueInfoProto)
 * directly in the browser to infer structure, shapes, parameter statistics,
 * memory footprint, FLOPs, and semantic roles in Italian.
 */

export interface InspectedTensorStats {
  count: number;
  byteSize: number;
  min: number;
  max: number;
  mean: number;
  std: number;
  l2Norm: number;
  sparsityPct: number; // % of weights with |w| < 1e-4
}

export interface InspectedInitializer {
  name: string;
  dims: number[];
  dataType: string;
  values: number[];
  stats: InspectedTensorStats;
}

export interface InspectedValueInfo {
  name: string;
  dims: number[];
  dataType: string;
}

export interface InspectedNode {
  id: string;
  name: string;
  opType: string;
  inputs: string[];
  outputs: string[];
  purpose: string;
  layerGroup: 'input' | 'hidden' | 'logits' | 'risk' | 'other';
  paramCount: number;
  estimatedFlops: number;
  outputShape: number[];
  memoryBytes: number;
  inputDetails: Array<{ name: string; dims: number[]; isInitializer: boolean }>;
}

export interface InspectedEdge {
  id: string;
  tensorName: string;
  fromId: string;
  fromLabel: string;
  toId: string;
  toLabel: string;
  kind: 'input' | 'activation' | 'weight' | 'bias' | 'output';
  dims: number[];
  byteSize: number;
  purpose: string;
}

export interface InspectedOnnxModel {
  irVersion: number;
  producerName: string;
  producerVersion: string;
  modelVersion: number;
  opsetVersion: number;
  docString: string;
  graphName: string;
  totalBytes: number;
  inputs: InspectedValueInfo[];
  outputs: InspectedValueInfo[];
  initializers: InspectedInitializer[];
  nodes: InspectedNode[];
  edges: InspectedEdge[];
  totalParams: number;
  totalFlops: number;
  totalWeightBytes: number;
}

const ONNX_DATA_TYPES: Record<number, string> = {
  0: 'UNDEFINED',
  1: 'FLOAT32',
  2: 'UINT8',
  3: 'INT8',
  4: 'UINT16',
  5: 'INT16',
  6: 'INT32',
  7: 'INT64',
  8: 'STRING',
  9: 'BOOL',
  10: 'FLOAT16',
  11: 'DOUBLE',
  12: 'UINT32',
  13: 'UINT64',
};

const DATA_TYPE_BYTES: Record<string, number> = {
  FLOAT32: 4,
  UINT8: 1,
  INT8: 1,
  UINT16: 2,
  INT16: 2,
  INT32: 4,
  INT64: 8,
  BOOL: 1,
  FLOAT16: 2,
  DOUBLE: 8,
  UINT32: 4,
  UINT64: 8,
};

class ProtoReader {
  private buf: Uint8Array;
  private view: DataView;
  pos = 0;
  readonly end: number;

  constructor(buf: Uint8Array, start = 0, end = buf.length) {
    this.buf = buf;
    this.view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    this.pos = start;
    this.end = end;
  }

  hasMore(): boolean {
    return this.pos < this.end;
  }

  readVarint(): number {
    let result = 0n;
    let shift = 0n;
    while (this.pos < this.end) {
      const b = this.buf[this.pos++];
      result |= BigInt(b & 0x7f) << shift;
      if ((b & 0x80) === 0) break;
      shift += 7n;
    }
    return Number(result);
  }

  readTag(): { field: number; wire: number } {
    const tag = this.readVarint();
    return { field: tag >>> 3, wire: tag & 0x7 };
  }

  readBytes(): Uint8Array {
    const len = this.readVarint();
    const slice = this.buf.subarray(this.pos, this.pos + len);
    this.pos += len;
    return slice;
  }

  readString(): string {
    return new TextDecoder().decode(this.readBytes());
  }

  skip(wire: number): void {
    if (wire === 0) {
      this.readVarint();
    } else if (wire === 1) {
      this.pos += 8;
    } else if (wire === 2) {
      const len = this.readVarint();
      this.pos += len;
    } else if (wire === 5) {
      this.pos += 4;
    } else {
      this.pos = this.end;
    }
  }
}

function parseTensorProto(bytes: Uint8Array): InspectedInitializer {
  const r = new ProtoReader(bytes);
  const dims: number[] = [];
  let dataTypeCode = 1;
  let name = '';
  let rawBytes: Uint8Array | null = null;
  const floatData: number[] = [];

  while (r.hasMore()) {
    const { field, wire } = r.readTag();
    if (field === 1) {
      if (wire === 2) {
        const sub = new ProtoReader(r.readBytes());
        while (sub.hasMore()) dims.push(sub.readVarint());
      } else {
        dims.push(r.readVarint());
      }
    } else if (field === 2 && wire === 0) {
      dataTypeCode = r.readVarint();
    } else if (field === 4) {
      if (wire === 2) {
        const b = r.readBytes();
        const f32 = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
        for (let i = 0; i < f32.length; i++) floatData.push(f32[i]);
      } else if (wire === 5) {
        const b = bytes.subarray(r.pos, r.pos + 4);
        r.pos += 4;
        floatData.push(new DataView(b.buffer, b.byteOffset, 4).getFloat32(0, true));
      }
    } else if (field === 8 && wire === 2) {
      name = r.readString();
    } else if (field === 9 && wire === 2) {
      rawBytes = r.readBytes();
    } else {
      r.skip(wire);
    }
  }

  const dataType = ONNX_DATA_TYPES[dataTypeCode] ?? `TYPE_${dataTypeCode}`;
  const dimsCount = dims.length > 0 ? dims.reduce((a, b) => a * Math.max(1, b), 1) : 0;
  const elemBytes = DATA_TYPE_BYTES[dataType] ?? 4;
  const byteSize = rawBytes ? rawBytes.byteLength : Math.max(dimsCount, floatData.length) * elemBytes;
  const count = dimsCount > 0 ? dimsCount : rawBytes ? Math.floor(rawBytes.byteLength / elemBytes) : floatData.length;

  const MAX_FULL_VALUES = 4096;
  const MAX_SAMPLE_COUNT = 2048;
  const values: number[] = [];

  let min = 0;
  let max = 0;
  let sum = 0;
  let sumSq = 0;
  let zeros = 0;
  let sampled = 0;

  if (rawBytes && dataType === 'FLOAT32' && rawBytes.byteLength >= 4) {
    const f32Len = Math.floor(rawBytes.byteLength / 4);
    const dv = new DataView(rawBytes.buffer, rawBytes.byteOffset, f32Len * 4);
    if (f32Len <= MAX_FULL_VALUES) {
      min = dv.getFloat32(0, true);
      max = min;
      for (let i = 0; i < f32Len; i++) {
        const v = dv.getFloat32(i * 4, true);
        values.push(v);
        if (Number.isFinite(v)) {
          if (v < min) min = v;
          if (v > max) max = v;
          sum += v;
          sumSq += v * v;
          if (Math.abs(v) < 1e-4) zeros++;
          sampled++;
        }
      }
    } else {
      // Sample evenly without allocating a giant JS number[] array
      const stride = Math.max(1, Math.floor(f32Len / MAX_SAMPLE_COUNT));
      let init = false;
      for (let i = 0; i < f32Len; i += stride) {
        const v = dv.getFloat32(i * 4, true);
        if (!Number.isFinite(v)) continue;
        if (!init) {
          min = v;
          max = v;
          init = true;
        }
        if (v < min) min = v;
        if (v > max) max = v;
        sum += v;
        sumSq += v * v;
        if (Math.abs(v) < 1e-4) zeros++;
        sampled++;
      }
    }
  } else if (floatData.length > 0) {
    const keepFull = floatData.length <= MAX_FULL_VALUES;
    const stride = keepFull ? 1 : Math.max(1, Math.floor(floatData.length / MAX_SAMPLE_COUNT));
    min = floatData[0];
    max = floatData[0];
    for (let i = 0; i < floatData.length; i += stride) {
      const v = floatData[i];
      if (keepFull) values.push(v);
      if (Number.isFinite(v)) {
        if (v < min) min = v;
        if (v > max) max = v;
        sum += v;
        sumSq += v * v;
        if (Math.abs(v) < 1e-4) zeros++;
        sampled++;
      }
    }
  }

  const n = Math.max(1, sampled);
  const mean = sum / n;
  const variance = Math.max(0, sumSq / n - mean * mean);
  const scaleFactor = sampled > 0 ? count / sampled : 1;

  return {
    name,
    dims,
    dataType,
    values,
    stats: {
      count,
      byteSize,
      min,
      max,
      mean,
      std: Math.sqrt(variance),
      l2Norm: Math.sqrt(sumSq * scaleFactor),
      sparsityPct: sampled > 0 ? (zeros / sampled) * 100 : 0,
    },
  };
}

function parseValueInfoProto(bytes: Uint8Array): InspectedValueInfo {
  const r = new ProtoReader(bytes);
  let name = '';
  const dims: number[] = [];
  let dataTypeCode = 1;

  while (r.hasMore()) {
    const { field, wire } = r.readTag();
    if (field === 1 && wire === 2) {
      name = r.readString();
    } else if (field === 2 && wire === 2) {
      const tp = new ProtoReader(r.readBytes());
      while (tp.hasMore()) {
        const tTag = tp.readTag();
        if (tTag.field === 1 && tTag.wire === 2) {
          const tt = new ProtoReader(tp.readBytes());
          while (tt.hasMore()) {
            const ttTag = tt.readTag();
            if (ttTag.field === 1 && ttTag.wire === 0) {
              dataTypeCode = tt.readVarint();
            } else if (ttTag.field === 2 && ttTag.wire === 2) {
              const shape = new ProtoReader(tt.readBytes());
              while (shape.hasMore()) {
                const sTag = shape.readTag();
                if (sTag.field === 1 && sTag.wire === 2) {
                  const dim = new ProtoReader(shape.readBytes());
                  let val = -1;
                  while (dim.hasMore()) {
                    const dTag = dim.readTag();
                    if (dTag.field === 1 && dTag.wire === 0) val = dim.readVarint();
                    else dim.skip(dTag.wire);
                  }
                  dims.push(val);
                } else {
                  shape.skip(sTag.wire);
                }
              }
            } else {
              tt.skip(ttTag.wire);
            }
          }
        } else {
          tp.skip(tTag.wire);
        }
      }
    } else {
      r.skip(wire);
    }
  }

  return {
    name,
    dims,
    dataType: ONNX_DATA_TYPES[dataTypeCode] ?? `TYPE_${dataTypeCode}`,
  };
}

function parseNodeProto(bytes: Uint8Array, index: number): {
  id: string;
  name: string;
  opType: string;
  inputs: string[];
  outputs: string[];
} {
  const r = new ProtoReader(bytes);
  const inputs: string[] = [];
  const outputs: string[] = [];
  let name = '';
  let opType = '';

  while (r.hasMore()) {
    const { field, wire } = r.readTag();
    if (field === 1 && wire === 2) inputs.push(r.readString());
    else if (field === 2 && wire === 2) outputs.push(r.readString());
    else if (field === 3 && wire === 2) name = r.readString();
    else if (field === 4 && wire === 2) opType = r.readString();
    else r.skip(wire);
  }

  return {
    id: `node_${index}`,
    name: name || `${opType}_${index}`,
    opType: opType || 'Unknown',
    inputs,
    outputs,
  };
}

function describeNodePurpose(opType: string, name: string): {
  purpose: string;
  layerGroup: InspectedNode['layerGroup'];
} {
  const ln = name.toLowerCase();
  if (ln.includes('hidden')) {
    if (opType === 'MatMul' || opType === 'Gemm') {
      return {
        layerGroup: 'hidden',
        purpose: 'Proietta le 16 feature di ingresso nei 12 neuroni nascosti tramite moltiplicazione matriciale (x · W1). Combina segnali testuali, numerici o visivi.',
      };
    }
    if (opType === 'Add') {
      return {
        layerGroup: 'hidden',
        purpose: 'Somma il vettore di soglia bias (b1) a ciascuno dei 12 neuroni nascosti per spostare il punto di attivazione.',
      };
    }
    if (opType === 'Relu') {
      return {
        layerGroup: 'hidden',
        purpose: 'Applica la non-linearità ReLU (max(0, z)): spegne i segnali negativi e lascia passare solo le attivazioni rilevanti verso le due teste di uscita.',
      };
    }
  }

  if (ln.includes('logits')) {
    if (opType === 'MatMul' || opType === 'Gemm') {
      return {
        layerGroup: 'logits',
        purpose: 'Combina le 12 attivazioni nascoste con i pesi W2 per calcolare i punteggi grezzi (logits) di ciascuna delle 4 classi decisionali.',
      };
    }
    if (opType === 'Add') {
      return {
        layerGroup: 'logits',
        purpose: 'Applica i bias di classe b2 per bilanciare la propensione di base tra le 4 decisioni prima della calibrazione Softmax.',
      };
    }
  }

  if (ln.includes('risk')) {
    if (opType === 'MatMul' || opType === 'Gemm') {
      return {
        layerGroup: 'risk',
        purpose: 'Proietta lo stato nascosto tramite Wr in un singolo scalare che sintetizza il livello di criticità o rischio complessivo.',
      };
    }
    if (opType === 'Add') {
      return {
        layerGroup: 'risk',
        purpose: 'Aggiunge il bias scalare br per centrare la scala di rischio intorno al punto neutro operativo.',
      };
    }
    if (opType === 'Sigmoid') {
      return {
        layerGroup: 'risk',
        purpose: 'Comprime il valore reale nell’intervallo [0, 1] tramite funzione sigmoide σ(z) = 1 / (1 + e⁻ᶻ) per ottenere la percentuale di rischio.',
      };
    }
  }

  const genericMap: Record<string, string> = {
    Conv: 'Convoluzione 2D/ND: applica filtri spaziali appresi per estrarre bordi, texture, forme e feature gerarchiche.',
    ConvTranspose: 'Convoluzione trasposta (deconvoluzione): aumenta la risoluzione spaziale della mappa di feature.',
    BatchNormalization: 'Normalizza canali per media e varianza stabilizzando la distribuzione delle attivazioni.',
    InstanceNormalization: 'Normalizzazione per singola immagine e canale, tipica dei modelli di style transfer.',
    LayerNormalization: 'Normalizza le feature lungo la dimensione nascosta (fondamentale nei Transformer NLP).',
    MaxPool: 'Pooling massimo: riduce la risoluzione mantenendo le attivazioni spaziali più forti.',
    AveragePool: 'Pooling medio: aggrega localmente i valori riducendo la dimensione della mappa di feature.',
    GlobalAveragePool: 'Riduce ogni canale spaziale alla sua media scalare prima del classificatore finale.',
    Concat: 'Concatena più tensori lungo un asse (usato in Inception, DenseNet, U-Net, FPN e YOLO).',
    Reshape: 'Riorganizza le dimensioni del tensore senza alterarne il contenuto numerico.',
    Flatten: 'Appiattisce le dimensioni spaziali in un vettore 2D pronto per i livelli densi.',
    Transpose: 'Permuta gli assi del tensore (es. conversione tra layout NCHW e NHWC).',
    Clip: 'Limita i valori tra un minimo e un massimo (es. ReLU6 [0, 6] in MobileNet v2).',
    LeakyRelu: 'ReLU con pendenza ridotta per valori negativi per evitare neuroni spenti.',
    Dropout: 'Livello di regolarizzazione (pass-through in fase di inferenza).',
    Unsqueeze: 'Inserisce una dimensione unitaria (es. batch o canale) nel tensore.',
    Squeeze: 'Rimuove dimensioni unitarie ridondanti dal tensore.',
    Gather: 'Seleziona righe o embedding da una tabella tramite indici (token NLP o anchor).',
    Pad: 'Aggiunge zeri o riflessi ai bordi dell’immagine prima di convoluzioni o pooling.',
    Resize: 'Ridimensiona spazialmente la feature map (nearest o bilinear) nei neck FPN/YOLO.',
    Upsample: 'Aumenta la risoluzione della feature map tramite interpolazione.',
    NonMaxSuppression: 'Filtra le bounding box sovrapposte mantenendo solo le rilevazioni migliori.',
    Constant: 'Produce un tensore costante incorporato nel grafo.',
    Shape: 'Legge dinamicamente la forma del tensore in ingresso.',
    Split: 'Divide un tensore in più rami paralleli lungo un asse.',
    Slice: 'Estrae una sotto-porzione indicizzata del tensore.',
    Mul: 'Moltiplicazione elemento per elemento (scaling, gating o attenzione).',
    Sub: 'Sottrazione elemento per elemento (centratura o normalizzazione input).',
    Div: 'Divisione elemento per elemento (normalizzazione o scala attention).',
    Sqrt: 'Radice quadrata elemento per elemento.',
    ReduceMean: 'Calcola la media lungo uno o più assi.',
    Cast: 'Converte il tipo numerico del tensore (es. FLOAT32 ↔ INT64).',
    Where: 'Selezione condizionale elemento per elemento.',
    Expand: 'Replica un tensore per broadcasting su una nuova forma.',
    MatMul: 'Moltiplicazione matriciale tra tensori: combina linearmente i segnali di ingresso con i pesi appresi.',
    Gemm: 'General Matrix Multiplication (α·A·B + β·C): livello denso completo con bias integrato.',
    Add: 'Somma elemento per elemento: applica un bias o una connessione residua (skip connection).',
    Relu: 'Attivazione ReLU max(0, x): introduce non-linearità mantenendo gradiente costante per valori positivi.',
    Sigmoid: 'Attivazione sigmoide: mappa il segnale in una probabilità o indice continuo tra 0 e 1.',
    Softmax: 'Normalizza i punteggi grezzi (logits) in una distribuzione di probabilità la cui somma è 100%.',
    Tanh: 'Attivazione tangente iperbolica: comprime il segnale tra -1 e +1.',
  };

  return {
    layerGroup: 'other',
    purpose: genericMap[opType] ?? `Operatore ONNX ${opType}: trasforma i tensori in ingresso secondo la specifica opset.`,
  };
}

function shapeSize(dims: number[]): number {
  if (dims.length === 0) return 0;
  return dims.reduce((a, b) => a * Math.max(1, b), 1);
}

export function inspectOnnxBinary(bytes: Uint8Array): InspectedOnnxModel {
  const root = new ProtoReader(bytes);
  let irVersion = 0;
  let producerName = 'Sconosciuto';
  let producerVersion = '';
  let modelVersion = 0;
  let opsetVersion = 0;
  let docString = '';
  let graphBytes: Uint8Array | null = null;

  while (root.hasMore()) {
    const { field, wire } = root.readTag();
    if (field === 1 && wire === 0) irVersion = root.readVarint();
    else if (field === 2 && wire === 2) producerName = root.readString();
    else if (field === 3 && wire === 2) producerVersion = root.readString();
    else if (field === 5 && wire === 0) modelVersion = root.readVarint();
    else if (field === 6 && wire === 2) docString = root.readString();
    else if (field === 7 && wire === 2) graphBytes = root.readBytes();
    else if (field === 8 && wire === 2) {
      const op = new ProtoReader(root.readBytes());
      while (op.hasMore()) {
        const oTag = op.readTag();
        if (oTag.field === 2 && oTag.wire === 0) opsetVersion = op.readVarint();
        else op.skip(oTag.wire);
      }
    } else {
      root.skip(wire);
    }
  }

  let graphName = 'graph';
  const rawNodes: Array<ReturnType<typeof parseNodeProto>> = [];
  const initializers: InspectedInitializer[] = [];
  const inputs: InspectedValueInfo[] = [];
  const outputs: InspectedValueInfo[] = [];

  if (graphBytes) {
    const g = new ProtoReader(graphBytes);
    let nodeIdx = 0;
    while (g.hasMore()) {
      const { field, wire } = g.readTag();
      if (field === 1 && wire === 2) rawNodes.push(parseNodeProto(g.readBytes(), nodeIdx++));
      else if (field === 2 && wire === 2) graphName = g.readString();
      else if (field === 5 && wire === 2) initializers.push(parseTensorProto(g.readBytes()));
      else if (field === 11 && wire === 2) inputs.push(parseValueInfoProto(g.readBytes()));
      else if (field === 12 && wire === 2) outputs.push(parseValueInfoProto(g.readBytes()));
      else g.skip(wire);
    }
  }

  const initMap = new Map<string, InspectedInitializer>();
  for (const init of initializers) initMap.set(init.name, init);

  const shapeMap = new Map<string, number[]>();
  for (const inp of inputs) shapeMap.set(inp.name, inp.dims);
  for (const init of initializers) shapeMap.set(init.name, init.dims);

  const producerByTensor = new Map<string, { id: string; label: string }>();
  for (const inp of inputs) producerByTensor.set(inp.name, { id: `in_${inp.name}`, label: inp.name });

  const nodes: InspectedNode[] = rawNodes.map((rn) => {
    const inputDetails = rn.inputs.map((inpName) => ({
      name: inpName,
      dims: shapeMap.get(inpName) ?? [],
      isInitializer: initMap.has(inpName),
    }));

    let outputShape: number[] = [];
    let estimatedFlops = 0;
    let paramCount = 0;

    for (const d of inputDetails) {
      if (d.isInitializer) paramCount += initMap.get(d.name)?.stats.count ?? 0;
    }

    const s0 = inputDetails[0]?.dims ?? [];
    const s1 = inputDetails[1]?.dims ?? [];

    if ((rn.opType === 'MatMul' || rn.opType === 'Gemm') && s0.length === 2 && s1.length === 2) {
      const m = Math.max(1, s0[0]);
      const k = Math.max(1, s0[1]);
      const n = Math.max(1, s1[1]);
      outputShape = [m, n];
      estimatedFlops = m * k * n * 2;
    } else if (rn.opType === 'Add' && s0.length > 0) {
      outputShape = [...s0];
      estimatedFlops = shapeSize(outputShape);
    } else if (['Relu', 'Sigmoid', 'Tanh', 'Softmax'].includes(rn.opType) && s0.length > 0) {
      outputShape = [...s0];
      estimatedFlops = shapeSize(outputShape) * (rn.opType === 'Relu' ? 1 : 4);
    } else if (s0.length > 0) {
      outputShape = [...s0];
      estimatedFlops = shapeSize(outputShape);
    }

    for (const outName of rn.outputs) {
      if (outputShape.length > 0) shapeMap.set(outName, outputShape);
      producerByTensor.set(outName, { id: rn.id, label: `${rn.opType} (${rn.name})` });
    }

    const { purpose, layerGroup } = describeNodePurpose(rn.opType, rn.name);

    return {
      id: rn.id,
      name: rn.name,
      opType: rn.opType,
      inputs: rn.inputs,
      outputs: rn.outputs,
      purpose,
      layerGroup,
      paramCount,
      estimatedFlops,
      outputShape,
      memoryBytes: shapeSize(outputShape) * 4,
      inputDetails,
    };
  });

  // Update declared outputs with inferred shapes if missing
  for (const out of outputs) {
    if (out.dims.length === 0 && shapeMap.has(out.name)) {
      out.dims = shapeMap.get(out.name)!;
    }
  }

  // Build explicit directed edges
  const edges: InspectedEdge[] = [];
  const outputNames = new Set(outputs.map((o) => o.name));
  const inputNames = new Set(inputs.map((i) => i.name));

  for (const node of nodes) {
    for (const inpName of node.inputs) {
      const dims = shapeMap.get(inpName) ?? [];
      const init = initMap.get(inpName);
      if (init) {
        const isBias = inpName.toLowerCase().startsWith('b') && dims.length <= 1;
        edges.push({
          id: `e_${inpName}_${node.id}`,
          tensorName: inpName,
          fromId: `init_${inpName}`,
          fromLabel: `${inpName} (${dims.join('×')})`,
          toId: node.id,
          toLabel: `${node.opType} · ${node.name}`,
          kind: isBias ? 'bias' : 'weight',
          dims,
          byteSize: init.stats.byteSize,
          purpose: isBias
            ? 'Vettore di soglia (bias) sommato alle attivazioni del livello.'
            : 'Matrice di pesi del modello moltiplicata per il segnale di ingresso.',
        });
      } else {
        const producer = producerByTensor.get(inpName);
        if (producer) {
          edges.push({
            id: `e_${producer.id}_${inpName}_${node.id}`,
            tensorName: inpName,
            fromId: producer.id,
            fromLabel: producer.label,
            toId: node.id,
            toLabel: `${node.opType} · ${node.name}`,
            kind: inputNames.has(inpName) ? 'input' : 'activation',
            dims,
            byteSize: shapeSize(dims) * 4,
            purpose: inputNames.has(inpName)
              ? 'Vettore di ingresso normalizzato fornito al modello ONNX dall’estrattore locale.'
              : 'Tensore intermedio (attivazione) calcolato dal livello precedente.',
          });
        }
      }
    }

    for (const outName of node.outputs) {
      if (outputNames.has(outName)) {
        const dims = shapeMap.get(outName) ?? [];
        edges.push({
          id: `e_${node.id}_out_${outName}`,
          tensorName: outName,
          fromId: node.id,
          fromLabel: `${node.opType} · ${node.name}`,
          toId: `out_${outName}`,
          toLabel: outName,
          kind: 'output',
          dims,
          byteSize: shapeSize(dims) * 4,
          purpose:
            outName === 'risk_score'
              ? 'Uscita continua [0, 1] che stima il livello di rischio complessivo.'
              : 'Uscita finale del modello ONNX passata a Softmax per calcolare le probabilità di classe.',
        });
      }
    }
  }

  const totalParams = initializers.reduce((s, init) => s + init.stats.count, 0);
  const totalWeightBytes = initializers.reduce((s, init) => s + init.stats.byteSize, 0);
  const totalFlops = nodes.reduce((s, n) => s + n.estimatedFlops, 0);

  return {
    irVersion,
    producerName,
    producerVersion,
    modelVersion,
    opsetVersion,
    docString,
    graphName,
    totalBytes: bytes.byteLength,
    inputs,
    outputs,
    initializers,
    nodes,
    edges,
    totalParams,
    totalFlops,
    totalWeightBytes,
  };
}
