import { FEATURE_LABELS, OnnxModelPreset } from '../types';

/**
 * Minimal pure-TypeScript Protobuf binary encoder that emits a valid ONNX
 * IR v8 / opset v13 ModelProto directly in the browser without external files
 * or network downloads.
 *
 * Graph architecture:
 *   input [1, 16] float32
 *     -> MatMul(input, W1) -> Add(b1) -> Relu -> h1 [1, 12]
 *     -> MatMul(h1, W2) -> Add(b2) -> logits [1, 4]
 *     -> MatMul(h1, Wr) -> Add(br) -> Sigmoid -> risk_score [1, 1]
 */

class ProtoWriter {
  private bytes: number[] = [];

  private writeVarint(value: number): void {
    let v = value >>> 0;
    while (v > 0x7f) {
      this.bytes.push((v & 0x7f) | 0x80);
      v >>>= 7;
    }
    this.bytes.push(v & 0x7f);
  }

  private writeVarint64(value: number): void {
    let v = BigInt(value);
    while (v > 0x7fn) {
      this.bytes.push(Number((v & 0x7fn) | 0x80n));
      v >>= 7n;
    }
    this.bytes.push(Number(v & 0x7fn));
  }

  writeTag(fieldNumber: number, wireType: number): void {
    this.writeVarint((fieldNumber << 3) | wireType);
  }

  writeInt64(fieldNumber: number, value: number): void {
    this.writeTag(fieldNumber, 0);
    this.writeVarint64(value);
  }

  writeInt32(fieldNumber: number, value: number): void {
    this.writeTag(fieldNumber, 0);
    this.writeVarint(value);
  }

  writeBytes(fieldNumber: number, data: Uint8Array): void {
    this.writeTag(fieldNumber, 2);
    this.writeVarint(data.length);
    for (let i = 0; i < data.length; i++) {
      this.bytes.push(data[i]);
    }
  }

  writeString(fieldNumber: number, str: string): void {
    const encoded = new TextEncoder().encode(str);
    this.writeBytes(fieldNumber, encoded);
  }

  writeMessage(fieldNumber: number, writer: ProtoWriter): void {
    this.writeBytes(fieldNumber, writer.finish());
  }

  finish(): Uint8Array {
    return new Uint8Array(this.bytes);
  }
}

function encodeTensorProto(name: string, dims: number[], floats: number[]): ProtoWriter {
  const tw = new ProtoWriter();
  // TensorProto.dims = field 1 (int64, repeated)
  for (const d of dims) {
    tw.writeInt64(1, d);
  }
  // TensorProto.data_type = field 2 (FLOAT = 1)
  tw.writeInt32(2, 1);
  // TensorProto.name = field 8
  tw.writeString(8, name);
  // TensorProto.raw_data = field 9 (little-endian float32 bytes)
  const buf = new ArrayBuffer(floats.length * 4);
  const view = new Float32Array(buf);
  for (let i = 0; i < floats.length; i++) {
    view[i] = floats[i];
  }
  tw.writeBytes(9, new Uint8Array(buf));
  return tw;
}

function encodeValueInfoProto(name: string, dims: number[]): ProtoWriter {
  // TensorShapeProto.Dimension
  const shape = new ProtoWriter();
  for (const d of dims) {
    const dim = new ProtoWriter();
    dim.writeInt64(1, d); // dim_value = 1
    shape.writeMessage(1, dim);
  }
  // TypeProto.Tensor
  const tensorType = new ProtoWriter();
  tensorType.writeInt32(1, 1); // elem_type = FLOAT (1)
  tensorType.writeMessage(2, shape);
  // TypeProto
  const typeProto = new ProtoWriter();
  typeProto.writeMessage(1, tensorType);
  // ValueInfoProto
  const vi = new ProtoWriter();
  vi.writeString(1, name);
  vi.writeMessage(2, typeProto);
  return vi;
}

function encodeNodeProto(opType: string, inputs: string[], outputs: string[], name: string): ProtoWriter {
  const node = new ProtoWriter();
  for (const inp of inputs) node.writeString(1, inp);
  for (const out of outputs) node.writeString(2, out);
  node.writeString(3, name);
  node.writeString(4, opType);
  return node;
}

export function buildOnnxModelBytes(preset: OnnxModelPreset): Uint8Array {
  const graph = new ProtoWriter();

  // GraphProto.node = field 1
  graph.writeMessage(1, encodeNodeProto('MatMul', ['input', 'W1'], ['h1_mm'], 'mm_hidden'));
  graph.writeMessage(1, encodeNodeProto('Add', ['h1_mm', 'b1'], ['h1_add'], 'add_hidden'));
  graph.writeMessage(1, encodeNodeProto('Relu', ['h1_add'], ['h1'], 'relu_hidden'));

  graph.writeMessage(1, encodeNodeProto('MatMul', ['h1', 'W2'], ['logits_mm'], 'mm_logits'));
  graph.writeMessage(1, encodeNodeProto('Add', ['logits_mm', 'b2'], ['logits'], 'add_logits'));

  graph.writeMessage(1, encodeNodeProto('MatMul', ['h1', 'Wr'], ['risk_mm'], 'mm_risk'));
  graph.writeMessage(1, encodeNodeProto('Add', ['risk_mm', 'br'], ['risk_raw'], 'add_risk'));
  graph.writeMessage(1, encodeNodeProto('Sigmoid', ['risk_raw'], ['risk_score'], 'sigmoid_risk'));

  // GraphProto.name = field 2
  graph.writeString(2, `decisio_${preset.id.replace(/-/g, '_')}`);

  // GraphProto.initializer = field 5
  graph.writeMessage(5, encodeTensorProto('W1', [preset.inputDim, preset.hiddenDim], preset.w1));
  graph.writeMessage(5, encodeTensorProto('b1', [preset.hiddenDim], preset.b1));
  graph.writeMessage(5, encodeTensorProto('W2', [preset.hiddenDim, preset.classes.length], preset.w2));
  graph.writeMessage(5, encodeTensorProto('b2', [preset.classes.length], preset.b2));
  graph.writeMessage(5, encodeTensorProto('Wr', [preset.hiddenDim, 1], preset.wr));
  graph.writeMessage(5, encodeTensorProto('br', [1], preset.br));

  // GraphProto.input = field 11
  graph.writeMessage(11, encodeValueInfoProto('input', [1, preset.inputDim]));

  // GraphProto.output = field 12
  graph.writeMessage(12, encodeValueInfoProto('logits', [1, preset.classes.length]));
  graph.writeMessage(12, encodeValueInfoProto('risk_score', [1, 1]));

  // OperatorSetIdProto (default domain "" opset 13)
  const opset = new ProtoWriter();
  opset.writeString(1, '');
  opset.writeInt64(2, 13);

  // ModelProto
  const model = new ProtoWriter();
  model.writeInt64(1, 8); // ir_version = 8
  model.writeString(2, 'Decisio Local ONNX Builder'); // producer_name
  model.writeString(3, '1.0'); // producer_version
  model.writeInt64(5, 1); // model_version
  model.writeString(6, preset.description); // doc_string
  model.writeMessage(7, graph); // graph = field 7
  model.writeMessage(8, opset); // opset_import = field 8

  return model.finish();
}

/**
 * Helper to build a readable [16 x 12] first-layer weight matrix from semantic
 * hidden neurons so the local ONNX graph yields calibrated, interpretable
 * multi-class predictions grounded in real document, numeric, and image features.
 */
function makeWeights(
  hiddenNeurons: Array<{ weights: Record<number, number>; bias: number }>,
  classWeights: number[][], // [4][12]
  classBiases: number[], // [4]
  riskWeights: number[], // [12]
  riskBias: number,
  logitScale = 0.24,
  riskScale = 0.22,
) {
  const inputDim = 16;
  const hiddenDim = 12;
  const w1 = new Array<number>(inputDim * hiddenDim).fill(0);
  const b1 = new Array<number>(hiddenDim).fill(0);

  for (let h = 0; h < hiddenDim; h++) {
    const neuron = hiddenNeurons[h];
    b1[h] = neuron.bias;
    for (let f = 0; f < inputDim; f++) {
      w1[f * hiddenDim + h] = neuron.weights[f] ?? 0;
    }
  }

  const w2 = new Array<number>(hiddenDim * 4).fill(0);
  for (let h = 0; h < hiddenDim; h++) {
    for (let c = 0; c < 4; c++) {
      w2[h * 4 + c] = classWeights[c][h] * logitScale;
    }
  }

  return {
    w1,
    b1,
    w2,
    b2: classBiases.map((b) => b * logitScale),
    wr: riskWeights.map((w) => w * riskScale),
    br: [riskBias * riskScale],
  };
}

// 16 feature index reference:
// 0 lexical, 1 positive, 2 risk, 3 urgency, 4 numDensity, 5 trend, 6 volatility,
// 7 structure, 8 volume, 9 brightness, 10 contrast, 11 edges, 12 pdf, 13 text, 14 image, 15 queryRel

const riskWeights = makeWeights(
  [
    { weights: { 1: 1.9, 5: 1.3, 0: 0.7, 7: 0.6 }, bias: 0.1 }, // h0: solid positive signal
    { weights: { 2: 2.3, 6: 1.2, 3: 0.8 }, bias: -0.1 }, // h1: explicit risk signal
    { weights: { 3: 2.0, 2: 1.1, 15: 0.5 }, bias: -0.05 }, // h2: urgency pressure
    { weights: { 4: 1.4, 7: 1.1, 8: 0.8, 13: 0.5 }, bias: 0.05 }, // h3: quantitative rigor
    { weights: { 6: 1.8, 5: -1.1, 2: 0.7 }, bias: 0.0 }, // h4: instability/decline
    { weights: { 5: 1.6, 1: 1.1, 6: -0.6 }, bias: 0.05 }, // h5: upward healthy trend
    { weights: { 10: 1.1, 11: 1.2, 14: 0.9, 9: -0.3 }, bias: 0.0 }, // h6: visual inspection anomaly
    { weights: { 9: 1.2, 14: 0.7, 10: 0.3 }, bias: 0.05 }, // h7: clean visual clarity
    { weights: { 12: 1.0, 7: 0.9, 8: 0.6 }, bias: 0.05 }, // h8: formal PDF documentation
    { weights: { 15: 1.4, 0: 0.8, 4: 0.6 }, bias: 0.05 }, // h9: high query evidence
    { weights: { 2: 1.5, 1: -1.0, 3: 1.2 }, bias: -0.1 }, // h10: compound critical flag
    { weights: { 1: 1.0, 12: 0.5, 13: 0.6, 7: 0.7 }, bias: 0.1 }, // h11: compliant baseline
  ],
  [
    // Approvato
    [1.6, -1.5, -1.1, 0.9, -1.1, 1.4, -0.3, 0.6, 0.5, 0.5, -1.4, 1.1],
    // Monitoraggio
    [0.5, -0.3, -0.1, 1.2, 0.4, 0.7, 0.4, 0.8, 0.8, 0.9, -0.3, 0.4],
    // Revisione
    [-0.7, 1.1, 1.2, 0.2, 1.1, -0.6, 0.8, -0.1, 0.2, 0.3, 0.7, -0.5],
    // Critico
    [-1.4, 2.0, 1.7, -0.3, 1.4, -1.3, 0.6, -0.4, -0.2, 0.1, 2.1, -1.1],
  ],
  [0.25, 0.35, -0.05, -0.45],
  [-1.3, 2.1, 1.4, -0.4, 1.3, -1.1, 0.5, -0.4, -0.3, 0.0, 1.9, -0.9],
  -0.55,
);

const forecastWeights = makeWeights(
  [
    { weights: { 5: 2.5, 1: 1.1, 4: 0.7 }, bias: -0.05 }, // h0: strong growth
    { weights: { 5: -2.0, 2: 1.2, 6: 0.8 }, bias: 0.3 }, // h1: contraction
    { weights: { 6: 2.2, 4: 0.9, 11: 0.4 }, bias: -0.05 }, // h2: volatility
    { weights: { 6: -1.1, 7: 1.1, 4: 0.8, 0: 0.6 }, bias: 0.25 }, // h3: stability
    { weights: { 1: 1.7, 5: 1.2, 15: 0.5 }, bias: 0.0 }, // h4: optimistic signals
    { weights: { 2: 1.8, 3: 1.0, 5: -0.8 }, bias: -0.05 }, // h5: headwinds
    { weights: { 13: 1.1, 4: 1.3, 8: 0.6 }, bias: 0.05 }, // h6: tabular series power
    { weights: { 12: 0.9, 7: 0.8, 0: 0.7 }, bias: 0.05 }, // h7: qualitative context
    { weights: { 14: 0.8, 9: 0.7, 10: 0.5 }, bias: 0.0 }, // h8: visual series signal
    { weights: { 11: 1.3, 6: 1.1, 14: 0.7 }, bias: -0.05 }, // h9: visual variance
    { weights: { 15: 1.2, 4: 0.9, 5: 0.8 }, bias: 0.0 }, // h10: forecast query match
    { weights: { 3: 1.5, 6: 1.0, 2: 0.6 }, bias: -0.05 }, // h11: abrupt shift
  ],
  [
    // Crescita
    [2.1, -1.5, -0.5, 0.3, 1.4, -1.2, 0.8, 0.2, 0.4, -0.3, 0.9, -0.6],
    // Stabile
    [0.2, -0.9, -1.4, 1.9, 0.5, -0.6, 0.6, 0.9, 0.6, -0.5, 0.4, -0.8],
    // Volatilità
    [-0.2, 0.6, 2.2, -0.8, -0.3, 0.7, 0.5, 0.1, 0.2, 1.2, 0.3, 1.2],
    // Contrazione
    [-1.6, 2.2, 0.8, -0.7, -1.1, 1.7, -0.2, -0.3, -0.2, 0.5, -0.4, 1.1],
  ],
  [-0.1, 0.2, -0.1, -0.35],
  [-1.2, 1.9, 1.4, -0.8, -0.9, 1.5, -0.1, -0.2, -0.1, 0.6, -0.2, 1.2],
  -0.4,
);

const priorityWeights = makeWeights(
  [
    { weights: { 3: 2.5, 2: 1.4, 15: 0.7 }, bias: -0.1 }, // h0: urgent critical
    { weights: { 2: 1.7, 6: 1.1, 8: 0.6 }, bias: 0.0 }, // h1: high attention
    { weights: { 12: 1.1, 13: 0.9, 7: 0.9 }, bias: 0.05 }, // h2: formal business doc
    { weights: { 1: 1.3, 3: -1.1, 2: -0.8 }, bias: 0.25 }, // h3: routine low priority
    { weights: { 4: 1.3, 8: 1.0, 7: 0.8 }, bias: 0.0 }, // h4: data-heavy file
    { weights: { 14: 1.0, 10: 0.9, 11: 0.9 }, bias: 0.0 }, // h5: inspection image
    { weights: { 15: 1.8, 0: 0.7, 7: 0.5 }, bias: 0.0 }, // h6: directly queried
    { weights: { 3: 1.9, 5: -0.9, 6: 1.0 }, bias: -0.05 }, // h7: deteriorating rapid
    { weights: { 8: 1.1, 12: 0.8, 4: 0.6 }, bias: 0.05 }, // h8: large document load
    { weights: { 0: 0.9, 9: 0.6, 1: 0.8 }, bias: 0.1 }, // h9: clean informational
    { weights: { 2: 1.3, 3: 1.8, 11: 0.5 }, bias: -0.1 }, // h10: immediate escalation
    { weights: { 6: 0.8, 7: 0.9, 13: 0.8 }, bias: 0.05 }, // h11: standard operational
  ],
  [
    // Bassa
    [-1.6, -1.2, 0.2, 1.9, -0.5, -0.3, -0.6, -1.2, -0.4, 1.2, -1.5, 0.2],
    // Normale
    [-0.5, -0.2, 1.1, 0.7, 0.6, 0.4, 0.4, -0.4, 0.3, 0.8, -0.6, 1.2],
    // Alta
    [0.9, 1.4, 0.5, -0.8, 0.9, 0.9, 1.0, 1.1, 0.9, -0.3, 0.8, 0.4],
    // Immediata
    [2.3, 1.4, -0.2, -1.3, 0.4, 0.6, 0.9, 1.6, 0.3, -0.6, 2.2, -0.3],
  ],
  [0.1, 0.3, 0.0, -0.45],
  [2.0, 1.4, -0.1, -1.2, 0.3, 0.5, 0.6, 1.3, 0.2, -0.6, 1.8, -0.1],
  -0.5,
);

export const VISION_FEATURE_LABELS: string[] = [
  'Ingombro sinistra',
  'Ingombro centro',
  'Ingombro destra',
  'Pericolo caldo SX',
  'Pericolo caldo C',
  'Pericolo caldo DX',
  'Spazio libero SX',
  'Spazio libero C',
  'Spazio libero DX',
  'Parete scura SX',
  'Parete scura DX',
  'Bordi centro',
  'Sbilanciamento SX→DX',
  'Sbilanciamento DX→SX',
  'Contrasto globale',
  'Allerta frontale',
];

// Vision feature index map:
// 0 occL, 1 occC, 2 occR, 3 hazL, 4 hazC, 5 hazR, 6 clearL, 7 clearC, 8 clearR,
// 9 darkL, 10 darkR, 11 edgesC, 12 diffLR (L>R => go R), 13 diffRL (R>L => go L), 14 contrast, 15 alertC

const arcadeVisionWeights = makeWeights(
  [
    { weights: { 2: 2.2, 5: 2.4, 10: 1.8, 13: 2.6, 6: 0.7 }, bias: -1.65 }, // h0: obstacle right -> go left
    { weights: { 0: 2.2, 3: 2.4, 9: 1.8, 12: 2.6, 8: 0.7 }, bias: -1.65 }, // h1: obstacle left -> go right
    { weights: { 7: 2.6, 1: -1.4, 4: -2.6, 15: -2.2 }, bias: 0.35 }, // h2: center open -> forward
    { weights: { 4: 3.0, 15: 2.5, 1: 1.5, 11: 0.9 }, bias: -1.35 }, // h3: front hazard -> shield/brake
    { weights: { 13: 2.8, 2: 1.5, 0: -1.4 }, bias: -1.55 }, // h4: left escape preference
    { weights: { 12: 2.8, 0: 1.5, 2: -1.4 }, bias: -1.55 }, // h5: right escape preference
    { weights: { 3: 2.4, 0: 1.2, 12: 1.2 }, bias: -0.9 }, // h6: red block left
    { weights: { 5: 2.4, 2: 1.2, 13: 1.2 }, bias: -0.9 }, // h7: red block right
    { weights: { 15: 2.6, 4: 2.4, 7: -1.3 }, bias: -1.25 }, // h8: emergency frontal cluster
    { weights: { 7: 1.8, 6: 0.5, 8: 0.5, 15: -1.8 }, bias: 0.2 }, // h9: clean symmetric corridor
    { weights: { 9: 2.6, 8: 1.1, 12: 1.3 }, bias: -1.35 }, // h10: dark barrier left
    { weights: { 10: 2.6, 6: 1.1, 13: 1.3 }, bias: -1.35 }, // h11: dark barrier right
  ],
  [
    // Sinistra
    [2.6, -1.5, -0.4, -0.7, 2.0, -1.2, -1.2, 2.2, -0.7, -0.3, -1.1, 1.9],
    // Avanza / Accelera
    [-0.9, -0.9, 2.4, -2.0, -0.4, -0.4, -0.8, -0.8, -2.0, 1.9, -0.6, -0.6],
    // Destra
    [-1.5, 2.6, -0.4, -0.7, -1.2, 2.0, 2.2, -1.2, -0.7, -0.3, 1.9, -1.1],
    // Frena / Scudo
    [-0.4, -0.4, -1.5, 2.9, -0.4, -0.4, 0.2, 0.2, 2.7, -0.8, 0.1, 0.1],
  ],
  [0.0, 0.15, 0.0, -0.2],
  [-0.2, -0.2, -1.8, 2.8, -0.3, -0.3, 0.4, 0.4, 2.6, -1.0, 0.3, 0.3],
  -0.4,
  0.14,
  0.22,
);

const robotVisionWeights = makeWeights(
  [
    { weights: { 2: 2.1, 5: 2.2, 10: 2.4, 13: 2.6, 6: 0.8 }, bias: -1.65 }, // h0: wall right -> turn left
    { weights: { 0: 2.1, 3: 2.2, 9: 2.4, 12: 2.6, 8: 0.8 }, bias: -1.65 }, // h1: wall left -> turn right
    { weights: { 7: 2.7, 1: -1.4, 4: -2.8, 15: -2.2 }, bias: 0.35 }, // h2: clear hallway -> forward
    { weights: { 4: 3.2, 15: 2.4, 1: 1.5, 11: 0.8 }, bias: -1.35 }, // h3: orange crate ahead -> stop
    { weights: { 9: 2.8, 8: 1.2, 12: 1.5 }, bias: -1.4 }, // h4: dark barrier left + bright door right
    { weights: { 10: 2.8, 6: 1.2, 13: 1.5 }, bias: -1.4 }, // h5: dark barrier right + bright door left
    { weights: { 13: 2.7, 2: 1.3, 0: -1.4 }, bias: -1.55 }, // h6: left clearance
    { weights: { 12: 2.7, 0: 1.3, 2: -1.4 }, bias: -1.55 }, // h7: right clearance
    { weights: { 4: 2.8, 15: 2.6, 7: -1.3 }, bias: -1.25 }, // h8: imminent collision
    { weights: { 7: 1.9, 6: 0.5, 8: 0.5, 4: -1.8 }, bias: 0.2 }, // h9: smooth corridor
    { weights: { 3: 2.3, 12: 1.2, 0: 1.2 }, bias: -0.9 }, // h10: hazard left
    { weights: { 5: 2.3, 13: 1.2, 2: 1.2 }, bias: -0.9 }, // h11: hazard right
  ],
  [
    // Gira a sinistra
    [2.5, -1.6, -0.4, -0.7, -1.4, 2.3, 2.0, -1.2, -0.7, -0.3, -1.0, 2.0],
    // Avanza
    [-0.9, -0.9, 2.4, -2.1, -0.5, -0.5, -0.4, -0.4, -2.1, 1.9, -0.6, -0.6],
    // Gira a destra
    [-1.6, 2.5, -0.4, -0.7, 2.3, -1.4, -1.2, 2.0, -0.7, -0.3, 2.0, -1.0],
    // Stop / Retromarcia
    [-0.4, -0.4, -1.6, 3.0, -0.2, -0.2, -0.4, -0.4, 2.8, -0.9, 0.2, 0.2],
  ],
  [0.0, 0.15, 0.0, -0.2],
  [-0.2, -0.2, -1.9, 2.9, 0.1, 0.1, -0.4, -0.4, 2.7, -1.0, 0.3, 0.3],
  -0.4,
  0.14,
  0.22,
);

export const ONNX_MODEL_PRESETS: OnnxModelPreset[] = [
  {
    id: 'risk-compliance',
    name: 'Rischio e Conformità',
    shortName: 'Rischio',
    description:
      'Modello decisionale locale a 16 ingressi per valutare conformità, anomalie e livello di rischio sui documenti caricati.',
    classes: [
      { id: 'approved', label: 'Approvato', color: '#16A34A', description: 'Parametri entro le soglie di sicurezza.' },
      { id: 'monitoring', label: 'Monitoraggio', color: '#2563EB', description: 'Andamento regolare con elementi da osservare.' },
      { id: 'review', label: 'Revisione', color: '#D97706', description: 'Richiede verifica umana su punti sensibili.' },
      { id: 'critical', label: 'Critico', color: '#DC2626', description: 'Rischio elevato o segnali di anomalia urgenti.' },
    ],
    inputDim: 16,
    hiddenDim: 12,
    ...riskWeights,
    featureLabels: FEATURE_LABELS,
  },
  {
    id: 'demand-forecast',
    name: 'Previsione Trend',
    shortName: 'Trend',
    description:
      'Modello predittivo locale per stimare crescita, stabilità, volatilità o contrazione da serie numeriche e documenti.',
    classes: [
      { id: 'growth', label: 'Crescita', color: '#16A34A', description: 'Segnale di espansione e trend positivo.' },
      { id: 'stable', label: 'Stabile', color: '#2563EB', description: 'Variazioni contenute e coerenza elevata.' },
      { id: 'volatility', label: 'Volatilità', color: '#D97706', description: 'Dispersione marcata nei valori osservati.' },
      { id: 'contraction', label: 'Contrazione', color: '#DC2626', description: 'Pressione negativa o riduzione dei volumi.' },
    ],
    inputDim: 16,
    hiddenDim: 12,
    ...forecastWeights,
    featureLabels: FEATURE_LABELS,
  },
  {
    id: 'doc-priority',
    name: 'Priorità Documentale',
    shortName: 'Priorità',
    description:
      'Classificatore locale per ordinare PDF, immagini e file di testo in base a urgenza operativa e densità informativa.',
    classes: [
      { id: 'low', label: 'Bassa', color: '#16A34A', description: 'Contenuto informativo senza urgenze.' },
      { id: 'normal', label: 'Normale', color: '#2563EB', description: 'Gestione pianificabile nel flusso standard.' },
      { id: 'high', label: 'Alta', color: '#D97706', description: 'Merita attenzione prioritaria.' },
      { id: 'immediate', label: 'Immediata', color: '#DC2626', description: 'Azione rapida consigliata.' },
    ],
    inputDim: 16,
    hiddenDim: 12,
    ...priorityWeights,
    featureLabels: FEATURE_LABELS,
  },
  {
    id: 'vision-arcade',
    name: 'Guida Arcade (Visione)',
    shortName: 'Arcade',
    description:
      'Modello ONNX per analizzare i 3 settori visivi (sinistra, centro, destra) di schermate di gioco e decidere la manovra ottimale.',
    classes: [
      { id: 'left', label: 'Sposta a sinistra', color: '#2563EB', description: 'Devia nella corsia sinistra libera.' },
      { id: 'forward', label: 'Avanza / Accelera', color: '#16A34A', description: 'Traiettoria centrale pulita.' },
      { id: 'right', label: 'Sposta a destra', color: '#0F766E', description: 'Devia nella corsia destra libera.' },
      { id: 'brake', label: 'Frena / Scudo', color: '#DC2626', description: 'Barriera frontale ravvicinata.' },
    ],
    inputDim: 16,
    hiddenDim: 12,
    ...arcadeVisionWeights,
    featureLabels: VISION_FEATURE_LABELS,
  },
  {
    id: 'vision-robot',
    name: 'Navigazione Robot (Visione)',
    shortName: 'Robot',
    description:
      'Modello ONNX per camera di bordo di un robot mobile: valuta pareti scure, ostacoli colorati e varchi liberi in locale.',
    classes: [
      { id: 'turn_left', label: 'Gira a sinistra', color: '#2563EB', description: 'Spazio libero prevalente sul lato sinistro.' },
      { id: 'forward', label: 'Avanza', color: '#16A34A', description: 'Corridoio frontale sgombro.' },
      { id: 'turn_right', label: 'Gira a destra', color: '#0F766E', description: 'Passaggio sicuro individuato a destra.' },
      { id: 'stop', label: 'Stop / Retromarcia', color: '#DC2626', description: 'Ostacolo frontale ad alto rischio di collisione.' },
    ],
    inputDim: 16,
    hiddenDim: 12,
    ...robotVisionWeights,
    featureLabels: VISION_FEATURE_LABELS,
  },
];

export const DOCUMENT_MODEL_PRESETS = ONNX_MODEL_PRESETS.filter(
  (p) => p.id !== 'vision-arcade' && p.id !== 'vision-robot',
);

export function getPresetById(id: string): OnnxModelPreset {
  return ONNX_MODEL_PRESETS.find((p) => p.id === id) ?? ONNX_MODEL_PRESETS[0];
}
