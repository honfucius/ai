import { pipeline } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3';

// 分頁元件
const tabTextBtn = document.getElementById('tabTextBtn');
const tabScanBtn = document.getElementById('tabScanBtn');
const textPanel = document.getElementById('textPanel');
const scanPanel = document.getElementById('scanPanel');

// 文字輸入元件
const questionInput = document.getElementById('questionInput');
const exampleBtn = document.getElementById('exampleBtn');
const clearTextBtn = document.getElementById('clearTextBtn');
const solveTextBtn = document.getElementById('solveTextBtn');

// 拍照與掃描元件
const openCameraBtn = document.getElementById('openCameraBtn');
const uploadBtn = document.getElementById('uploadBtn');
const uploadInput = document.getElementById('uploadInput');
const cameraContainer = document.getElementById('cameraContainer');
const video = document.getElementById('video');
const captureBtn = document.getElementById('captureBtn');
const closeCameraBtn = document.getElementById('closeCameraBtn');
const previewContainer = document.getElementById('previewContainer');
const previewImg = document.getElementById('previewImg');
const clearImgBtn = document.getElementById('clearImgBtn');
const canvas = document.getElementById('canvas');
const solveScanBtn = document.getElementById('solveScanBtn');

// 狀態與結果元件
const loading = document.getElementById('loading');
const loadingText = document.getElementById('loadingText');
const errorBox = document.getElementById('errorBox');
const resultSection = document.getElementById('resultSection');
const displayQuestion = document.getElementById('displayQuestion');
const resultOutput = document.getElementById('resultOutput');

let mediaStream = null;
let currentDataUrl = null;
let solverPipeline = null;
let isBusy = false;

// --- 模式切換 ---
tabTextBtn.addEventListener('click', () => switchTab('text'));
tabScanBtn.addEventListener('click', () => switchTab('scan'));

function switchTab(mode) {
  hideError();
  if (mode === 'text') {
    stopCamera();
    tabTextBtn.classList.add('active');
    tabTextBtn.setAttribute('aria-selected', 'true');
    tabScanBtn.classList.remove('active');
    tabScanBtn.setAttribute('aria-selected', 'false');
    textPanel.classList.remove('hidden');
    scanPanel.classList.add('hidden');
  } else {
    tabScanBtn.classList.add('active');
    tabScanBtn.setAttribute('aria-selected', 'true');
    tabTextBtn.classList.remove('active');
    tabTextBtn.setAttribute('aria-selected', 'false');
    scanPanel.classList.remove('hidden');
    textPanel.classList.add('hidden');
  }
}

// --- 模式一：手動輸入文字解題 ---
exampleBtn.addEventListener('click', () => {
  questionInput.value = `If it _____ tomorrow, we will stay at home and watch a movie.
(A) rain
(B) rains
(C) rained
(D) will rain`;
  hideError();
});

clearTextBtn.addEventListener('click', () => {
  questionInput.value = '';
  hideError();
  resultSection.classList.add('hidden');
  questionInput.focus();
});

solveTextBtn.addEventListener('click', async () => {
  const text = questionInput.value.trim();
  if (!text) {
    showError('請先輸入英文題目內容。');
    questionInput.focus();
    return;
  }

  hideError();
  try {
    await solveQuestionText(text);
  } catch (err) {
    showError(`解題失敗：${err.message}`);
    setLoading(false);
  }
});

// --- 模式二：拍照 / 圖片掃描 ---
openCameraBtn.addEventListener('click', async () => {
  hideError();
  clearPreview();

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError('此瀏覽器不支援即時相機，請改用「拍照 / 選擇圖片」。');
    return;
  }

  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' } },
      audio: false
    });
    video.srcObject = mediaStream;
    cameraContainer.classList.remove('hidden');
  } catch (err) {
    showError(`無法開啟相機：${err.message}`);
  }
});

captureBtn.addEventListener('click', () => {
  if (!video.videoWidth) return;
  const dataUrl = prepareImageForOCR(video);
  stopCamera();
  setPreview(dataUrl);
});

closeCameraBtn.addEventListener('click', stopCamera);
uploadBtn.addEventListener('click', () => uploadInput.click());

uploadInput.addEventListener('change', (e) => {
  const file = e.target.files[0];
  if (!file) return;

  hideError();
  stopCamera();

  const reader = new FileReader();
  reader.onload = (event) => {
    const img = new Image();
    img.onload = () => {
      const dataUrl = prepareImageForOCR(img);
      setPreview(dataUrl);
    };
    img.src = event.target.result;
  };
  reader.readAsDataURL(file);
  uploadInput.value = '';
});

clearImgBtn.addEventListener('click', () => {
  clearPreview();
  resultSection.classList.add('hidden');
});

solveScanBtn.addEventListener('click', async () => {
  if (!currentDataUrl) return;

  hideError();
  setLoading(true, '步驟 1/2：正在辨識圖片中的英文文字...');

  try {
    const ocrResult = await window.Tesseract.recognize(currentDataUrl, 'eng', {
      logger: (msg) => {
        if (msg.status === 'recognizing text') {
          const pct = Math.round((msg.progress || 0) * 100);
          setLoading(true, `步驟 1/2：辨識英文文字中... ${pct}%`);
        }
      }
    });

    const extractedText = ocrResult.data.text.trim();
    if (!extractedText) {
      throw new Error('圖片中未辨識出英文文字，請重拍或切換到「直接輸入題目」手動輸入。');
    }

    // 同步填入文字輸入框，方便使用者之後修改重解
    questionInput.value = extractedText;
    await solveQuestionText(extractedText);
  } catch (err) {
    showError(`處理失敗：${err.message}`);
    setLoading(false);
  }
});

// --- 本地 AI 模型解題核心 ---
async function solveQuestionText(questionText) {
  displayQuestion.textContent = questionText;
  resultOutput.textContent = 'AI 思考中...';
  resultSection.classList.remove('hidden');

  setLoading(true, '載入本地 AI 模型中（首次需要下載，請稍候）...');

  if (!solverPipeline) {
    solverPipeline = await pipeline(
      'text-generation',
      'onnx-community/Qwen2.5-0.5B-Instruct',
      {
        dtype: 'q4',
        progress_callback: (info) => {
          if (info.status === 'progress' && typeof info.progress === 'number') {
            setLoading(
              true,
              `首次下載本地 AI 模型中... ${Math.round(info.progress)}%`
            );
          }
        }
      }
    );
  }

  setLoading(true, '本地 AI 正在分析題目與文法...');

  const messages = [
    {
      role: 'system',
      content:
        'You are an English teacher. Read the English question carefully, give the correct answer first, and then briefly explain the grammar or vocabulary reason in Traditional Chinese.'
    },
    {
      role: 'user',
      content: `請找出正確答案並用繁體中文簡短解析：\n\n${questionText}`
    }
  ];

  const output = await solverPipeline(messages, {
    max_new_tokens: 256,
    do_sample: false
  });

  const generated = output?.[0]?.generated_text;
  const reply = Array.isArray(generated)
    ? generated[generated.length - 1]?.content
    : String(generated || '');

  resultOutput.textContent = reply.trim() || '無法產生解答，請確認題目內容是否完整。';
  setLoading(false);
}

// 圖片縮放與灰階增強
function prepareImageForOCR(source, maxWidth = 1400) {
  const ctx = canvas.getContext('2d');
  let width = source.videoWidth || source.naturalWidth;
  let height = source.videoHeight || source.naturalHeight;

  if (width > maxWidth) {
    height = Math.round((height * maxWidth) / width);
    width = maxWidth;
  }

  canvas.width = width;
  canvas.height = height;
  ctx.filter = 'grayscale(100%) contrast(135%)';
  ctx.drawImage(source, 0, 0, width, height);
  ctx.filter = 'none';

  return canvas.toDataURL('image/jpeg', 0.9);
}

function setPreview(dataUrl) {
  currentDataUrl = dataUrl;
  previewImg.src = dataUrl;
  previewContainer.classList.remove('hidden');
  solveScanBtn.disabled = isBusy;
}

function clearPreview() {
  currentDataUrl = null;
  previewImg.src = '';
  previewContainer.classList.add('hidden');
  solveScanBtn.disabled = true;
}

function stopCamera() {
  if (mediaStream) {
    mediaStream.getTracks().forEach((track) => track.stop());
    mediaStream = null;
  }
  video.srcObject = null;
  cameraContainer.classList.add('hidden');
}

function setLoading(state, text = '') {
  isBusy = state;
  loading.classList.toggle('hidden', !state);
  if (text) loadingText.textContent = text;
  solveTextBtn.disabled = state;
  solveScanBtn.disabled = state || !currentDataUrl;
}

function showError(message) {
  errorBox.textContent = message;
  errorBox.classList.remove('hidden');
}

function hideError() {
  errorBox.textContent = '';
  errorBox.classList.add('hidden');
}
