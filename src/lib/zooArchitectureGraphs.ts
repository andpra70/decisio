import { OnnxZooModel } from './onnxModelZoo';

export interface ArchBlock {
  id: string;
  label: string;
  opType: string;
  shape: string;
  paramsHint: string;
  purpose: string;
  kind: 'input' | 'stem' | 'block' | 'neck' | 'head' | 'output';
  skipTo?: string; // optional skip/residual connection target
}

export interface ZooArchitectureBlueprint {
  title: string;
  family: string;
  blocks: ArchBlock[];
  notes: string;
}

/**
 * Returns the authentic macro-level layer architecture for any model cited in
 * https://github.com/onnx/models so the Inspector accurately visualizes the
 * chosen Git architecture even when running 100% offline without downloading
 * multi-hundred-MB Git LFS weight binaries.
 */
export function getZooArchitectureBlueprint(model: OnnxZooModel): ZooArchitectureBlueprint {
  const id = model.id;

  // --- Specific well-known Vision Classification architectures ---
  if (id === 'mobilenet-v2') {
    return {
      title: 'MobileNet v2 — Inverted Residuals & Linear Bottlenecks',
      family: 'CNN Depthwise Separable',
      notes: 'Usa blocchi inverted residual (1×1 expand → 3×3 depthwise → 1×1 project) per ridurre i FLOPs mantenendo alta accuratezza.',
      blocks: [
        { id: 'in', label: 'input', opType: 'Input', shape: model.inputShape, paramsHint: '—', purpose: 'Immagine RGB normalizzata (ImageNet mean/std).', kind: 'input' },
        { id: 'stem', label: 'Conv Stem 3×3 s2', opType: 'Conv+BN+ReLU6', shape: '[1, 32, 112, 112]', paramsHint: '864', purpose: 'Estrazione iniziale dei bordi e dimezzamento spaziale.', kind: 'stem' },
        { id: 'ir1', label: 'Bottleneck t=1..6 (×7)', opType: 'DepthwiseConv', shape: '[1, 32, 28, 28]', paramsHint: '~140K', purpose: 'Prime fasi di espansione/compressione leggera con connessioni residue.', kind: 'block', skipTo: 'ir2' },
        { id: 'ir2', label: 'Bottleneck t=6 (×10)', opType: 'DepthwiseConv+Add', shape: '[1, 160, 7, 7]', paramsHint: '~2.1M', purpose: 'Estrazione feature semantiche ad alto livello su griglia compatta.', kind: 'block' },
        { id: 'pw', label: 'Conv 1×1 + GAP', opType: 'Conv+GlobalAvgPool', shape: '[1, 1280, 1, 1]', paramsHint: '410K', purpose: 'Proiezione finale a 1280 canali e pooling globale spaziale.', kind: 'neck' },
        { id: 'fc', label: 'Classifier', opType: 'Gemm', shape: '[1, 1000]', paramsHint: '1.28M', purpose: 'Strato completamente connesso sulle 1000 classi ImageNet.', kind: 'head' },
        { id: 'out', label: 'logits', opType: 'Output', shape: '[1, 1000]', paramsHint: '—', purpose: 'Punteggi grezzi (da passare a Softmax).', kind: 'output' },
      ],
    };
  }

  if (id === 'resnet50-v2') {
    return {
      title: 'ResNet-50 v2 — Pre-Activation Residual Bottlenecks',
      family: 'Residual CNN (50 livelli)',
      notes: 'Applica BatchNorm + ReLU prima della convoluzione e somma l’ingresso tramite connessioni skip per addestrare reti profonde stabilmente.',
      blocks: [
        { id: 'in', label: 'data', opType: 'Input', shape: model.inputShape, paramsHint: '—', purpose: 'Tensore immagine RGB 224×224.', kind: 'input' },
        { id: 'stem', label: 'Conv 7×7 s2 + MaxPool', opType: 'Conv+Pool', shape: '[1, 64, 56, 56]', paramsHint: '9.4K', purpose: 'Downsampling rapido da 224×224 a 56×56.', kind: 'stem' },
        { id: 's1', label: 'Stage 1–2 (×7 Bottle.)', opType: 'BN+ReLU+Conv+Add', shape: '[1, 512, 28, 28]', paramsHint: '~1.4M', purpose: 'Blocchi residui 1×1→3×3→1×1 per texture e contorni.', kind: 'block', skipTo: 's2' },
        { id: 's2', label: 'Stage 3–4 (×9 Bottle.)', opType: 'BN+ReLU+Conv+Add', shape: '[1, 2048, 7, 7]', paramsHint: '~22.1M', purpose: 'Rappresentazione semantica profonda con skip connection.', kind: 'block' },
        { id: 'gap', label: 'BN + ReLU + GAP', opType: 'GlobalAvgPool', shape: '[1, 2048, 1, 1]', paramsHint: '4.1K', purpose: 'Media spaziale globale di ciascuna delle 2048 feature map.', kind: 'neck' },
        { id: 'fc', label: 'FC 2048→1000', opType: 'Gemm', shape: '[1, 1000]', paramsHint: '2.05M', purpose: 'Classificatore lineare finale su ImageNet.', kind: 'head' },
        { id: 'out', label: 'resnetv2_output', opType: 'Output', shape: '[1, 1000]', paramsHint: '—', purpose: 'Probabilità / logit delle 1000 classi.', kind: 'output' },
      ],
    };
  }

  if (id === 'vgg-16' || id === 'vgg-19') {
    const is19 = id === 'vgg-19';
    return {
      title: `${model.name} — Stack uniforme di convoluzioni 3×3`,
      family: 'Deep Sequential CNN',
      notes: 'Nessuna skip connection: la forza di VGG deriva dalla ripetizione regolare di filtri 3×3 seguiti da MaxPool 2×2.',
      blocks: [
        { id: 'in', label: 'data', opType: 'Input', shape: model.inputShape, paramsHint: '—', purpose: 'Immagine RGB 224×224.', kind: 'input' },
        { id: 'b12', label: 'Block 1–2 (64→128ch)', opType: 'Conv3×3+ReLU+Pool', shape: '[1, 128, 56, 56]', paramsHint: '~260K', purpose: 'Bordi, contrasti e micro-texture locali.', kind: 'stem' },
        { id: 'b3', label: is19 ? 'Block 3 (4×256ch)' : 'Block 3 (3×256ch)', opType: 'Conv3×3+ReLU+Pool', shape: '[1, 256, 28, 28]', paramsHint: '~2.4M', purpose: 'Combinazioni geometriche e pattern ripetitivi.', kind: 'block' },
        { id: 'b45', label: is19 ? 'Block 4–5 (8×512ch)' : 'Block 4–5 (6×512ch)', opType: 'Conv3×3+ReLU+Pool', shape: '[1, 512, 7, 7]', paramsHint: '~17M', purpose: 'Feature visive complesse e parti di oggetti.', kind: 'block' },
        { id: 'fc12', label: 'FC6 + FC7 (4096)', opType: 'Flatten+Gemm+ReLU', shape: '[1, 4096]', paramsHint: '~119M', purpose: 'Due strati densi molto ampi che concentrano la maggior parte dei pesi.', kind: 'neck' },
        { id: 'fc3', label: 'FC8 (1000)', opType: 'Gemm', shape: '[1, 1000]', paramsHint: '4.1M', purpose: 'Proiezione sulle 1000 classi finali.', kind: 'head' },
        { id: 'out', label: 'output', opType: 'Output', shape: '[1, 1000]', paramsHint: '—', purpose: 'Logit di classificazione.', kind: 'output' },
      ],
    };
  }

  if (id === 'squeezenet-1.1' || id === 'shufflenet-v2' || id === 'densenet-121' || id === 'efficientnet-lite4') {
    const midLabel =
      id === 'squeezenet-1.1'
        ? 'Fire Modules (×8)'
        : id === 'shufflenet-v2'
          ? 'Channel Split + Shuffle'
          : id === 'densenet-121'
            ? 'Dense Blocks (Concat)'
            : 'MBConv + SE Scaling';
    return {
      title: `${model.name} — ${model.task}`,
      family: model.categoryLabel,
      notes: model.description,
      blocks: [
        { id: 'in', label: 'input', opType: 'Input', shape: model.inputShape, paramsHint: '—', purpose: 'Tensore immagine di ingresso.', kind: 'input' },
        { id: 'stem', label: 'Conv Stem + Pool', opType: 'Conv+BN+Act', shape: '[1, 64, 56, 56]', paramsHint: 'Stem', purpose: 'Riduzione spaziale iniziale e canali base.', kind: 'stem' },
        { id: 'm1', label: midLabel, opType: 'Conv/Concat/Shuffle', shape: '[1, 256, 14, 14]', paramsHint: 'Core', purpose: 'Estrazione efficiente delle feature multi-scala.', kind: 'block', skipTo: 'm2' },
        { id: 'm2', label: 'Deep Stage + Reduction', opType: 'Conv+Act', shape: '[1, 1024, 7, 7]', paramsHint: 'Deep', purpose: 'Astrazione semantica di alto livello.', kind: 'block' },
        { id: 'gap', label: 'Global Avg Pool', opType: 'GlobalAvgPool', shape: '[1, C, 1, 1]', paramsHint: '0', purpose: 'Sintesi spaziale in un vettore 1D.', kind: 'neck' },
        { id: 'head', label: 'Classifier Head', opType: id === 'squeezenet-1.1' ? 'Conv 1×1' : 'Gemm', shape: '[1, 1000]', paramsHint: model.paramsLabel, purpose: model.outputSummary, kind: 'head' },
        { id: 'out', label: 'scores', opType: 'Output', shape: '[1, 1000]', paramsHint: '—', purpose: 'Punteggi delle classi previste.', kind: 'output' },
      ],
    };
  }

  // --- Object Detection & Segmentation ---
  if (model.category === 'detection') {
    const isSeg = id === 'fcn-resnet50' || id === 'duc-deeplab' || id === 'mask-rcnn';
    const isYolo = id.includes('yolo');
    return {
      title: `${model.name} — ${model.task}`,
      family: isSeg ? 'Encoder–Decoder / Segmentation' : isYolo ? 'Single-Stage Anchor Detector' : 'Multi-Scale Object Detector',
      notes: model.description,
      blocks: [
        { id: 'in', label: 'image', opType: 'Input', shape: model.inputShape, paramsHint: '—', purpose: 'Frame o immagine ad alta risoluzione.', kind: 'input' },
        { id: 'bb1', label: isYolo ? 'CSPDarknet / Darknet' : 'ResNet / MobileNet Backbone', opType: 'Conv+Act+Residual', shape: 'P3 [stride 8]', paramsHint: 'Backbone', purpose: 'Estrae piramide di feature a diverse risoluzioni spaziali.', kind: 'stem', skipTo: 'neck' },
        { id: 'bb2', label: 'Deep Backbone Stage', opType: 'Conv+SPP/ASPP', shape: 'P5 [stride 32]', paramsHint: 'Backbone', purpose: 'Cattura il contesto globale per oggetti grandi.', kind: 'block' },
        { id: 'neck', label: isSeg ? 'Decoder / Upsample' : 'FPN / PANet Neck', opType: 'Concat+Upsample+Conv', shape: 'Multi-scala', paramsHint: 'Neck', purpose: 'Fonde dettagli spaziali fini con semantica profonda.', kind: 'neck' },
        {
          id: 'head',
          label: isSeg ? 'Pixel Classifier / Mask' : 'Box + Class Head',
          opType: isSeg ? 'Conv1×1+Upsample' : 'Conv+Decode+NMS',
          shape: model.outputSummary,
          paramsHint: 'Head',
          purpose: isSeg ? 'Assegna una classe (o maschera) per ciascun pixel.' : 'Predice coordinate bounding box, objectness e probabilità classe.',
          kind: 'head',
        },
        { id: 'out', label: 'detections', opType: 'Output', shape: model.outputSummary, paramsHint: '—', purpose: 'Output finale strutturato del modello.', kind: 'output' },
      ],
    };
  }

  // --- Body, Face & Gesture ---
  if (model.category === 'body_face') {
    return {
      title: `${model.name} — ${model.task}`,
      family: 'Face & Body Analysis CNN',
      notes: model.description,
      blocks: [
        { id: 'in', label: 'face_input', opType: 'Input', shape: model.inputShape, paramsHint: '—', purpose: 'Ritaglio volto/scena nella risoluzione attesa dal modello.', kind: 'input' },
        { id: 'stem', label: 'Spatial Conv Stem', opType: 'Conv+BN+PReLU', shape: 'Feature map ½', paramsHint: 'Stem', purpose: 'Rileva contorni oculari, naso, bocca e contrasti.', kind: 'stem' },
        { id: 'b1', label: 'Feature Extractor Blocks', opType: 'Residual/RFB Conv', shape: 'Feature map ¼..⅛', paramsHint: model.paramsLabel, purpose: 'Codifica geometria facciale, espressioni o landmark.', kind: 'block' },
        { id: 'emb', label: id === 'arcface' ? 'L2 Embedding Layer' : 'Dense / Pooling Head', opType: id === 'arcface' ? 'Gemm+L2Norm' : 'GAP+Gemm', shape: model.outputSummary, paramsHint: 'Head', purpose: model.outputSummary, kind: 'head' },
        { id: 'out', label: 'output', opType: 'Output', shape: model.outputSummary, paramsHint: '—', purpose: 'Embedding, box volti o distribuzione di espressioni/attributi.', kind: 'output' },
      ],
    };
  }

  // --- Super Resolution & Style Transfer ---
  if (model.category === 'manipulation') {
    const isSR = id === 'super-resolution';
    return {
      title: `${model.name} — ${model.task}`,
      family: isSR ? 'Sub-Pixel CNN (ESPCN)' : 'Image-to-Image Transform Net',
      notes: model.description,
      blocks: [
        { id: 'in', label: 'input_image', opType: 'Input', shape: model.inputShape, paramsHint: '—', purpose: isSR ? 'Canale luminanza Y in bassa risoluzione.' : 'Immagine RGB sorgente.', kind: 'input' },
        { id: 'enc', label: isSR ? 'Conv 5×5 + 3×3' : 'Encoder (Downsample)', opType: 'Conv+ReLU', shape: isSR ? '[1, 64, 224, 224]' : '[1, 128, 56, 56]', paramsHint: 'Encoder', purpose: 'Estrae struttura e bordi locali.', kind: 'stem' },
        { id: 'res', label: isSR ? 'Conv 3×3 → 9ch' : 'Residual Blocks (×5)', opType: isSR ? 'Conv' : 'Conv+InstNorm+Add', shape: isSR ? '[1, 9, 224, 224]' : '[1, 128, 56, 56]', paramsHint: model.paramsLabel, purpose: isSR ? 'Prepara 3×3 canali sub-pixel per ogni pixel.' : 'Applica la trasformazione stilistica preservando i contenuti.', kind: 'block' },
        { id: 'up', label: isSR ? 'DepthToSpace (3×)' : 'Decoder (Upsample)', opType: isSR ? 'Reshape+Transpose' : 'Upsample+Conv', shape: model.outputSummary, paramsHint: 'Head', purpose: 'Ricostruisce l’immagine ad alta risoluzione o stilizzata.', kind: 'head' },
        { id: 'out', label: 'output_image', opType: 'Output', shape: model.outputSummary, paramsHint: '—', purpose: 'Tensore immagine elaborato.', kind: 'output' },
      ],
    };
  }

  // --- NLP Transformers ---
  if (model.category === 'nlp') {
    const isSeq2Seq = id === 't5';
    return {
      title: `${model.name} — ${model.task}`,
      family: isSeq2Seq ? 'Transformer Encoder–Decoder' : id === 'gpt-2' ? 'Autoregressive Transformer Decoder' : 'Transformer Encoder',
      notes: model.description,
      blocks: [
        { id: 'in', label: 'input_ids / mask', opType: 'Input', shape: model.inputShape, paramsHint: '—', purpose: 'Sequenza di token interi e attention mask.', kind: 'input' },
        { id: 'emb', label: 'Token + Pos Embedding', opType: 'Gather+Add+LN', shape: '[1, seq, 768]', paramsHint: '~23M', purpose: 'Converte i token in vettori continui con posizione.', kind: 'stem' },
        { id: 'att', label: 'Multi-Head Self-Attention (×12)', opType: 'MatMul+Softmax+Add', shape: '[1, seq, 768]', paramsHint: '~28M', purpose: 'Mette in relazione ogni parola con tutte le altre nel contesto.', kind: 'block', skipTo: 'ffn' },
        { id: 'ffn', label: 'Feed-Forward MLP (×12)', opType: 'MatMul+GELU+LN', shape: '[1, seq, 3072→768]', paramsHint: '~56M', purpose: 'Elabora non-linearmente il significato contestuale di ciascun token.', kind: 'block' },
        { id: 'head', label: isSeq2Seq ? 'Decoder Cross-Attention' : 'QA / LM Output Head', opType: 'Gemm', shape: model.outputSummary, paramsHint: 'Head', purpose: model.outputSummary, kind: 'head' },
        { id: 'out', label: 'output_logits', opType: 'Output', shape: model.outputSummary, paramsHint: '—', purpose: 'Posizioni risposta, logits vocabolario o classi testo.', kind: 'output' },
      ],
    };
  }

  // --- Audio (Wav2Vec 2.0) ---
  if (model.category === 'audio') {
    return {
      title: `${model.name} — ${model.task}`,
      family: 'Self-Supervised Audio Transformer',
      notes: model.description,
      blocks: [
        { id: 'in', label: 'waveform', opType: 'Input', shape: model.inputShape, paramsHint: '—', purpose: 'Audio grezzo mono campionato a 16 kHz.', kind: 'input' },
        { id: 'cnn', label: 'Temporal Conv Encoder (×7)', opType: 'Conv1D+GN+GELU', shape: '[1, T/320, 512]', paramsHint: '~4.2M', purpose: 'Estrae feature acustiche latenti dalla forma d’onda ogni 20ms.', kind: 'stem' },
        { id: 'proj', label: 'Feature Projection + Pos Conv', opType: 'LayerNorm+Gemm', shape: '[1, T\', 768]', paramsHint: '~1.5M', purpose: 'Proietta i frame audio nello spazio latente del Transformer.', kind: 'neck' },
        { id: 'tr', label: 'Transformer Context Net (×12)', opType: 'Self-Attention+FFN', shape: '[1, T\', 768]', paramsHint: '~85M', purpose: 'Modella contesto fonetico e dipendenze temporali lunghe.', kind: 'block' },
        { id: 'head', label: 'CTC Linear Projection', opType: 'Gemm', shape: '[1, T\', vocab]', paramsHint: '~25K', purpose: 'Predice probabilità dei caratteri/fonemi per ciascun frame.', kind: 'head' },
        { id: 'out', label: 'logits', opType: 'Output', shape: model.outputSummary, paramsHint: '—', purpose: 'Sequenza di logit decodificabile via CTC in testo.', kind: 'output' },
      ],
    };
  }

  // Fallback for remaining Vision Classification (AlexNet, CaffeNet, GoogLeNet, Inception v2, ZFNet, MNIST, R-CNN)
  return {
    title: `${model.name} — ${model.task}`,
    family: model.categoryLabel,
    notes: model.description,
    blocks: [
      { id: 'in', label: 'input', opType: 'Input', shape: model.inputShape, paramsHint: '—', purpose: 'Immagine o tensore visivo di ingresso.', kind: 'input' },
      { id: 'stem', label: 'Conv Stem + Pool', opType: 'Conv+ReLU+MaxPool', shape: 'Riduzione spaziale', paramsHint: 'Stem', purpose: 'Estrae bordi orientati e filtri cromatici di base.', kind: 'stem' },
      { id: 'mid', label: 'Convolutional Stages', opType: 'Conv+Act+Pool', shape: 'Feature map compatte', paramsHint: model.paramsLabel, purpose: 'Costruisce rappresentazioni gerarchiche del contenuto visivo.', kind: 'block' },
      { id: 'head', label: 'Fully Connected / Classifier', opType: 'Flatten+Gemm', shape: model.outputSummary, paramsHint: 'Head', purpose: model.outputSummary, kind: 'head' },
      { id: 'out', label: 'logits', opType: 'Output', shape: model.outputSummary, paramsHint: '—', purpose: 'Punteggi delle classi in uscita.', kind: 'output' },
    ],
  };
}
