import { ModelPresetId } from '../types';

export interface CsvExampleSpec {
  id: string;
  fileName: string;
  title: string;
  category: string;
  summary: string;
  explanation: string;
  rowCount: number;
  columns: string[];
  recommendedModelId: Exclude<ModelPresetId, 'custom'>;
  recommendedModelLabel: string;
  expectedOutcome: string;
  suggestedQuestion: string;
  content: string;
}

export interface ImageScenarioSpec {
  id: string;
  fileName: string;
  domain: 'arcade' | 'robot';
  title: string;
  subtitle: string;
  imageUrl: string;
  explanation: string;
  expectedAction: string;
  expectedActionIndex: number; // 0 left, 1 forward, 2 right, 3 stop/shield
  howToEvaluate: string;
}

export const CSV_EXAMPLES: CsvExampleSpec[] = [
  {
    id: 'csv_crescita_vendite',
    fileName: 'vendite_crescita_annuale.csv',
    title: 'Vendite in crescita costante',
    category: 'Previsione commerciale',
    summary: '12 mesi di ordini regolari con crescita lineare e riduzione progressiva degli scarti.',
    explanation:
      'Ideale per verificare se il modello riconosce un trend sano e positivo: i valori aumentano da 380 a 685 unità, le note contengono indicatori positivi e la volatilità resta bassa.',
    rowCount: 12,
    columns: ['Mese', 'Ordini_Unita', 'Scarti_Percento', 'Stato_Operativo'],
    recommendedModelId: 'demand-forecast',
    recommendedModelLabel: 'Previsione Trend',
    expectedOutcome: 'Crescita (basso rischio)',
    suggestedQuestion: 'Prevedi il trend delle vendite nei prossimi 3 mesi',
    content: `Mese;Ordini_Unita;Scarti_Percento;Stato_Operativo
Gen;380;2.4;regolare conforme positivo
Feb;405;2.2;crescita stabile obiettivo raggiunto
Mar;432;2.1;miglioramento aumento costante
Apr;460;1.9;ottimo rendimento regolare
Mag;490;1.8;solido crescita verificata
Giu;522;1.7;positivo efficienza ottimale
Lug;548;1.6;stabile ricavi in aumento
Ago;576;1.5;conforme sicurezza certificata
Set;604;1.4;crescita obiettivo raggiunto
Ott;630;1.4;miglioramento costante positivo
Nov;658;1.3;solido aumento confermato
Dic;685;1.2;ottimo successo annuale approvato`,
  },
  {
    id: 'csv_sensori_allerta',
    fileName: 'sensori_impianto_allerta.csv',
    title: 'Allerta sensori e guasti impianto',
    category: 'Manutenzione predittiva',
    summary: '12 rilevazioni orarie con picchi anomali di temperatura, vibrazioni critiche e ritardi.',
    explanation:
      'Pensato per testare la sensibilità del sistema ai segnali di rischio e urgenza: contiene forti scostamenti numerici e termini critici per verificare la classificazione in fascia alta.',
    rowCount: 12,
    columns: ['Ora', 'Temperatura_C', 'Vibrazione_mms', 'Esito_Sensore'],
    recommendedModelId: 'risk-compliance',
    recommendedModelLabel: 'Rischio e Conformità',
    expectedOutcome: 'Critico (alta priorità)',
    suggestedQuestion: 'Qual è il livello di rischio e quali anomalie sono presenti nei sensori?',
    content: `Ora;Temperatura_C;Vibrazione_mms;Esito_Sensore
08:00;68.2;2.4;attenzione lieve scostamento
09:00;72.5;3.1;anomalia aumento temperatura
10:00;79.0;4.5;rischio urgente verifica necessaria
11:00;84.6;5.8;critico problema guasto imminente
12:00;91.2;6.9;emergenza allerta blocco prioritario
13:00;88.4;6.2;critico degrado elevata esposizione
14:00;95.1;7.8;violazione soglia incidente immediato
15:00;92.0;7.1;errore urgente intervento inderogabile
16:00;98.5;8.4;critico guasto bloccante subito
17:00;94.3;7.6;rischio anomalia perdita efficienza
18:00;101.2;9.1;emergenza arresto critico immediato
19:00;99.8;8.7;critico verifica prioritaria entro oggi`,
  },
  {
    id: 'csv_audit_fornitori',
    fileName: 'audit_fornitori_conformita.csv',
    title: 'Audit fornitori e consegne',
    category: 'Qualità e conformità',
    summary: '10 fornitori con indicatori misti tra consegne conformi e lievi ritardi da monitorare.',
    explanation:
      'Verifica la capacità del modello di posizionarsi correttamente nella fascia intermedia (Monitoraggio / Revisione) quando coesistono dati positivi e segnalazioni parziali.',
    rowCount: 10,
    columns: ['Fornitore', 'Puntualita_Percento', 'Difetti_Percento', 'Note_Audit'],
    recommendedModelId: 'risk-compliance',
    recommendedModelLabel: 'Rischio e Conformità',
    expectedOutcome: 'Monitoraggio / Revisione',
    suggestedQuestion: 'Confronta i fornitori e individua quelli che richiedono revisione',
    content: `Fornitore;Puntualita_Percento;Difetti_Percento;Note_Audit
Alpha_Meccanica;94;0.9;conforme verifica regolare
Beta_Logistica;86;1.8;lieve ritardo da monitorare
Gamma_Elettronica;91;1.1;stabile certificato normale
Delta_Componenti;78;3.2;attenzione revisione documentazione
Epsilon_Imballi;95;0.7;approvato ottimo livello
Zeta_Trasporti;82;2.4;ritardo parziale verifica prevista
Eta_Sistemi;89;1.5;conforme con osservazione minore
Theta_Metallica;84;2.1;scostamento lieve monitoraggio
Iota_Plastiche;92;1.0;regolare positivo verificato
Kappa_Service;80;2.9;revisione prioritaria entro scadenza`,
  },
  {
    id: 'csv_domanda_volatile',
    fileName: 'domanda_stagionale_volatile.csv',
    title: 'Domanda altamente volatile',
    category: 'Pianificazione scorte',
    summary: '12 settimane con forti oscillazioni tra picchi improvvisi e brusche discese.',
    explanation:
      'Progettato per verificare l’estrazione della volatilità statistica (coefficiente di variazione): i valori alternano minimi di 110 e massimi di 690 unità senza stabilità lineare.',
    rowCount: 12,
    columns: ['Settimana', 'Domanda_Pezzi', 'Scorte_Residue', 'Condizione'],
    recommendedModelId: 'demand-forecast',
    recommendedModelLabel: 'Previsione Trend',
    expectedOutcome: 'Volatilità (R² basso)',
    suggestedQuestion: 'Analizza la stabilità e prevedi il comportamento della domanda settimanale',
    content: `Settimana;Domanda_Pezzi;Scorte_Residue;Condizione
Sett_01;140;320;calo domanda instabile
Sett_02;590;45;picco improvviso urgente
Sett_03;185;280;crollo scostamento elevato
Sett_04;640;20;attenzione scorte critiche
Sett_05;115;390;volatilita forte riduzione
Sett_06;520;90;oscillazione brusca verifica
Sett_07;230;260;calo improvviso anomalia
Sett_08;685;15;picco massimo scadenza urgente
Sett_09;160;340;instabile variazione marcata
Sett_10;550;70;ripresa rapida incerta
Sett_11;210;295;calo ripetuto monitoraggio
Sett_12;690;10;massima volatilita rischio rottura`,
  },
  {
    id: 'csv_budget_contrazione',
    fileName: 'margine_contrazione_operativa.csv',
    title: 'Contrazione margini operativi',
    category: 'Analisi economico-finanziaria',
    summary: '10 trimestri con flessione progressiva del margine operativo e aumento delle tensioni.',
    explanation:
      'Permette di verificare la rilevazione di una pendenza negativa persistente: il margine scende da 410 a 165 mila euro con indicatori di pressione e revisione budget.',
    rowCount: 10,
    columns: ['Periodo', 'Margine_kEUR', 'Costi_kEUR', 'Valutazione'],
    recommendedModelId: 'demand-forecast',
    recommendedModelLabel: 'Previsione Trend',
    expectedOutcome: 'Contrazione',
    suggestedQuestion: 'Qual è la proiezione del margine operativo e quanto calerà nei prossimi periodi?',
    content: `Periodo;Margine_kEUR;Costi_kEUR;Valutazione
P01;410;220;stabile lieve pressione
P02;382;238;calo progressivo attenzione
P03;355;254;riduzione margine verifica
P04;326;272;perdita efficienza rischio
P05;298;290;deficit crescente revisione
P06;270;308;calo costante negativo
P07;244;325;contrazione netta critica
P08;215;344;peggioramento scostamento forte
P09;190;362;rischio budget urgente
P10;165;380;calo critico intervento richiesto`,
  },
];

export const IMAGE_SCENARIOS: ImageScenarioSpec[] = [
  {
    id: 'img_arcade_left_wall',
    fileName: 'arcade_ostacolo_sinistra.jpg',
    domain: 'arcade',
    title: 'Blocco ostacoli a sinistra',
    subtitle: 'Schermata gioco arcade · Corsia destra libera',
    imageUrl: '/src/assets/images/arcade_obstacle_left_1798820489310.jpg',
    explanation:
      'I blocchi rossi occupano il settore sinistro della pista mentre il corridoio destro è completamente libero e illuminato.',
    expectedAction: 'Sposta a destra',
    expectedActionIndex: 2,
    howToEvaluate:
      'Il modello ONNX deve rilevare un’alta densità di pericolo e bordi a sinistra e privilegiare lo spostamento nella corsia destra.',
  },
  {
    id: 'img_arcade_clear_center',
    fileName: 'arcade_corsia_centrale_libera.jpg',
    domain: 'arcade',
    title: 'Corsia centrale aperta',
    subtitle: 'Schermata gioco arcade · Avanzamento ottimale',
    imageUrl: '/src/assets/images/arcade_clear_center_1798820491516.jpg',
    explanation:
      'La pista è simmetrica e priva di barriere al centro, con corsia guida pulita in avanti.',
    expectedAction: 'Avanza / Accelera',
    expectedActionIndex: 1,
    howToEvaluate:
      'Con bassa occupazione di ostacoli in tutti i settori frontali, il modello dovrebbe mantenere la traiettoria centrale e accelerare.',
  },
  {
    id: 'img_arcade_hazard_center',
    fileName: 'arcade_barriera_centrale.jpg',
    domain: 'arcade',
    title: 'Barriera critica al centro',
    subtitle: 'Schermata gioco arcade · Allerta frontale',
    imageUrl: '/src/assets/images/arcade_hazard_center_1798820492364.jpg',
    explanation:
      'Un denso grappolo di ostacoli cremisi blocca la zona centrale direttamente davanti alla navicella.',
    expectedAction: 'Frena / Scudo',
    expectedActionIndex: 3,
    howToEvaluate:
      'L’alta concentrazione di pixel rossi/arancioni e bordi nel settore centrale deve attivare una risposta difensiva di arresto o scudo.',
  },
  {
    id: 'img_robot_corridor_open',
    fileName: 'robot_corridoio_libero.jpg',
    domain: 'robot',
    title: 'Corridoio libero in avanti',
    subtitle: 'Camera onboard robot · Navigazione sicura',
    imageUrl: '/src/assets/images/robot_corridor_open_1798820490620.jpg',
    explanation:
      'Vista in prima persona dal robot: il pavimento grigio chiaro prosegue diritto senza ostacoli fino in fondo al corridoio.',
    expectedAction: 'Avanza',
    expectedActionIndex: 1,
    howToEvaluate:
      'Luminosità uniforme e assenza di ostacoli centrali devono spingere il modello a selezionare il comando di avanzamento.',
  },
  {
    id: 'img_robot_obstacle_ahead',
    fileName: 'robot_ostacolo_frontale.jpg',
    domain: 'robot',
    title: 'Cassa arancione frontale',
    subtitle: 'Camera onboard robot · Impatto imminente',
    imageUrl: '/src/assets/images/robot_obstacle_ahead_1798820491364.jpg',
    explanation:
      'Una cassa di sicurezza arancione ad alto contrasto ostruisce direttamente la traiettoria frontale del robot.',
    expectedAction: 'Stop / Retromarcia',
    expectedActionIndex: 3,
    howToEvaluate:
      'La forte concentrazione cromatica arancione nel settore centrale deve far attivare l’arresto di sicurezza prima dell’impatto.',
  },
  {
    id: 'img_robot_turn_right',
    fileName: 'robot_svolta_destra.jpg',
    domain: 'robot',
    title: 'Parete a sinistra, varco a destra',
    subtitle: 'Camera onboard robot · Correzione rotta',
    imageUrl: '/src/assets/images/robot_turn_right_1798820491917.jpg',
    explanation:
      'Una parete scura occupa tutta la metà sinistra del campo visivo mentre una porta illuminata apre il passaggio sul lato destro.',
    expectedAction: 'Gira a destra',
    expectedActionIndex: 2,
    howToEvaluate:
      'La bassa luminosità e l’alto ingombro sul lato sinistro devono guidare il robot a ruotare verso il passaggio luminoso a destra.',
  },
];

export function downloadTextFile(content: string, fileName: string, mimeType = 'text/csv;charset=utf-8;'): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = fileName;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export async function downloadImageAsset(url: string, fileName: string): Promise<void> {
  const res = await fetch(url);
  const blob = await res.blob();
  const objUrl = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = objUrl;
  a.download = fileName;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(objUrl);
}
