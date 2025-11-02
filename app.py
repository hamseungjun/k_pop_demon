import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import time

# --------------------------
# 설정
# --------------------------
MODEL_PATH = "best_model.pth"
NUM_CLASSES = 9  # 00-08까지 9개 클래스
IMG_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 클래스 이름 매핑 (crawling.py의 순서대로, 9개 클래스만)
# train.py에서는 00-08 폴더를 사용하여 9개 클래스 학습
CLASS_NAMES = [
    "루미",           # 0 (폴더 00)
    "더피",        # 1 (폴더 01)
    "허준봉",  # 2 (폴더 02)
    "로맨스",        # 3 (폴더 04, 03은 비어있음)
    "미스터리",        # 4 (폴더 05)
    "베이비",        # 5 (폴더 06)
    "애비",            # 6 (폴더 07)
    "진우",          # 7 (폴더 08)
    "조이" ,  # 8 (폴더 09, crawling.py의 9번째)
    "미라"           # 9 (추가 캐릭터, 모델에는 없을 수 있음)
]

# 캐릭터 정보 (이미지 경로와 특징)
CHARACTER_INFO = {
    0: {
        "name": "루미",
        "image_path": "./characters/romy.jpeg",
        "description": "밝고 에너지 넘치는 분위기 메이커. 긍정적인 마인드와 친근한 미소로 주변 사람들을 환하게 만들어주는 캐릭터입니다. 활발하고 도전적인 성격으로 어디서든 눈에 띄는 존재감을 가지고 있어요."
    },
    1: {
        "name": "더피",
        "image_path": "./characters/dufy.jpeg",
        "description": "차분하고 신중한 리더 타입. 깊이 있는 사고력과 탁월한 판단력으로 팀을 이끌어가는 카리스마를 지녔습니다. 안정감 있고 신뢰할 수 있는 성격으로 주변 사람들에게 든든한 버팀목이 되어줍니다."
    },
    2: {
        "name": "허준봉",
        "image_path": "./characters/hujun.jpeg",
        "description": "유머 감각이 뛰어난 엔터테이너. 유쾌한 에너지와 재치 있는 말솜씨로 분위기를 밝게 만들어요. 트러블을 유머러스하게 해결하는 능력이 뛰어나며, 어려운 상황에서도 긍정적인 시각을 유지합니다."
    },
    3: {
        "name": "로맨스",
        "image_path": "./characters/romance.jpeg",
        "description": "감성적이고 로맨틱한 매력의 소유자. 아름다운 것들을 좋아하며 예술적 감각이 뛰어납니다. 섬세하고 다정한 마음으로 사람들에게 따뜻함을 전하는 감성파 캐릭터예요."
    },
    4: {
        "name": "미스터리",
        "image_path": "./characters/mystary.webp",
        "description": "신비롭고 매력적인 아우라를 가진 캐릭터. 깊이 있는 눈빛과 독특한 개성으로 주변의 호기심을 자아냅니다. 예측 불가능한 면모와 카리스마 있는 분위기로 늘 주목받는 존재입니다."
    },
    5: {
        "name": "베이비",
        "image_path": "./characters/baby.jpeg",
        "description": "순수하고 사랑스러운 매력이 넘치는 캐릭터. 밝은 에너지와 귀여운 외모로 사람들의 마음을 사로잡습니다. 천진난만하고 긍정적인 에너지를 뿜어내며 주변에 행복을 전파해요."
    },
    6: {
        "name": "애비",
        "image_path": "./characters/aby.jpeg",
        "description": "강인하고 독립적인 성격의 도전자. 뛰어난 실력과 확고한 자신감으로 목표를 향해 나아갑니다. 현실적이면서도 도전 정신이 강해 어떤 어려움도 극복해내는 리더십을 가지고 있어요."
    },
    7: {
        "name": "진우",
        "image_path": "./characters/jinu.jpeg",
        "description": "차분하고 지적인 인상의 전략가. 뛰어난 분석력과 논리적 사고를 바탕으로 문제를 해결합니다. 신뢰할 수 있고 책임감이 강한 성격으로 팀에서 가장 든든한 지원자가 되어줍니다."
    },
    8: {
        "name": "조이",
        "image_path": "./characters/joy.jpeg",
        "description": "밝고 긍정적인 에너지의 활력소. 활발하고 사교적인 성격으로 주변 사람들과 쉽게 친해집니다. 즐거움과 행복을 전달하는 분위기 메이커로서 어디서든 환영받는 인기 캐릭터입니다."
    },
    9: {
        "name": "미라",
        "image_path": "./characters/mira.jpeg",
        "description": "우아하고 세련된 매력을 가진 스타일리시. 고급스러운 분위기와 섬세한 감각으로 눈에 띄는 존재입니다. 자신만의 독특한 스타일과 개성을 가지고 있어 언제나 멋진 포스를 자랑해요."
    }
}

# --------------------------
# 모델 로드 함수
# --------------------------
@st.cache_resource
def load_model():
    """모델 로드 및 캐싱"""
    model = models.resnet50(pretrained=False)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, NUM_CLASSES)
    
    # 저장된 모델 가중치 로드
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(DEVICE)
    model.eval()
    
    return model

# --------------------------
# 이미지 전처리
# --------------------------
def preprocess_image(image):
    """이미지 전처리"""
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    image_tensor = transform(image).unsqueeze(0)
    return image_tensor

# --------------------------
# 예측 함수
# --------------------------
def predict(model, image_tensor):
    """이미지 예측"""
    with torch.no_grad():
        image_tensor = image_tensor.to(DEVICE)
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        
        # Top 3 예측 결과
        top3_prob, top3_indices = torch.topk(probabilities, min(3, NUM_CLASSES))
        
        results = []
        for i in range(len(top3_indices)):
            class_idx = top3_indices[i].item()
            prob = top3_prob[i].item()
            results.append({
                'class': class_idx,
                'name': CLASS_NAMES[class_idx],
                'probability': prob
            })
        
        return results

# --------------------------
# Streamlit 앱
# --------------------------
def main():
    st.set_page_config(
        page_title="K-POP 데몬헌터스",
        page_icon="🎤",
        layout="wide"
    )
    
    # 메인 타이틀 스타일링
    st.markdown("""
    <style>
    .main-title {
        text-align: center;
        font-size: 3rem;
        font-weight: bold;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.5rem;
    }
    .sub-title {
        text-align: center;
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="main-title">🎤 K-POP 데몬헌터스 분류기</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">웹캠으로 나를 찾아보세요!</div>', unsafe_allow_html=True)
    st.markdown("---")
    
    # 모델 로드
    try:
        model = load_model()
        st.sidebar.success("✓ 모델 로드 완료!")
    except Exception as e:
        st.sidebar.error(f"모델 로드 실패: {e}")
        st.stop()
    
    # 사이드바 정보
    st.sidebar.markdown("### 📖 사용 방법")
    st.sidebar.markdown("""
    1. **웹캠 권한 허용**
       - 왼쪽 웹캠 영역에서 권한을 허용해주세요
    
    2. **얼굴 촬영**
       - 카메라 앞에 얼굴을 보여주세요
       - **"Take a picture"** 버튼을 클릭하세요
    
    3. **결과 확인**
       - 오른쪽에서 자동으로 분류 결과가 표시됩니다
       - 각 캐릭터의 확률과 특징을 확인할 수 있습니다
    """)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**디바이스**: {DEVICE}")
    
    # 세션 스테이트 초기화
    if 'character_info' not in st.session_state:
        st.session_state['character_info'] = CHARACTER_INFO.copy()
    
    # 섹션 구분선 스타일
    st.markdown("""
    <style>
    .divider {
        border-left: 3px solid #e0e0e0;
        height: 100%;
        position: absolute;
        left: 50%;
        margin-left: -1.5px;
        top: 0;
    }
    .divider-gradient {
        border-left: 2px solid;
        border-image: linear-gradient(to bottom, transparent, #667eea, transparent) 1;
        height: 100%;
        position: absolute;
        left: 50%;
        margin-left: -1px;
        top: 0;
    }
    [data-testid="stHorizontalBlock"] > div:nth-child(1) {
        padding-right: 2rem;
    }
    [data-testid="stHorizontalBlock"] > div:nth-child(2) {
        padding-left: 2rem;
        border-left: 2px solid #e9ecef;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # 웹캠 및 분류
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📹 웹캠")
        img_file_buffer = st.camera_input(
            "웹캠으로 얼굴을 촬영하세요",
            help="웹캠 권한을 허용해주세요"
        )
        
        if img_file_buffer is not None:
            # 이미지 읽기
            image = Image.open(img_file_buffer)
            
            # 바로 예측 실행
            with st.spinner("분류 중..."):
                # 이미지 전처리
                image_tensor = preprocess_image(image)
                
                # 예측
                results = predict(model, image_tensor)
                
                # 결과 저장
                st.session_state['results'] = results
                st.session_state['image'] = image
        
        # 따봉 기능
        st.markdown("---")
        st.markdown("#### 👍 재밌었다면 따봉 눌러주세요!")
        
        # 세션 스테이트 초기화
        if 'thumbs_up_count' not in st.session_state:
            st.session_state['thumbs_up_count'] = 0
        
        # 따봉 버튼과 카운트 표시
        col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
        with col_btn2:
            if st.button("👍", use_container_width=True, key="thumbs_up"):
                st.session_state['thumbs_up_count'] += 1
                st.rerun()
        
        st.markdown(f"<div style='text-align: center; font-size: 1.5rem; margin-top: 1rem;'>"
                   f"<strong>따봉 {st.session_state['thumbs_up_count']}개</strong></div>", 
                   unsafe_allow_html=True)
    
    with col2:
        if 'results' in st.session_state and 'image' in st.session_state:
            results = st.session_state['results']
            image = st.session_state['image']
            
            # 최상위 예측 결과만 표시
            top_result = results[0]
            class_idx = top_result['class']
            char_info = st.session_state.get('character_info', CHARACTER_INFO).get(class_idx, {})
            prob_percent = top_result['probability'] * 100
            
            # 스타일링
            st.markdown("""
            <style>
            .character-name {
                font-size: 2.5rem;
                font-weight: bold;
                text-align: center;
                margin: 1.5rem 0;
                color: #333;
            }
            .probability-text {
                font-size: 1.3rem;
                text-align: center;
                margin-top: 1rem;
                color: #666;
            }
            .description-box {
                background: #f8f9fa;
                padding: 1.5rem;
                border-radius: 15px;
                margin-top: 1.5rem;
                border: 1px solid #e9ecef;
            }
            .image-container {
                display: flex;
                justify-content: center;
                align-items: center;
                margin: 1rem 0;
            }
            </style>
            """, unsafe_allow_html=True)
            
            # 캐릭터 이미지 표시 (중앙 정렬, 작은 크기로)
            char_img_path = char_info.get('image_path', None)
            if char_img_path:
                try:
                    char_image = Image.open(char_img_path)
                    # 이미지를 중앙 정렬하여 표시
                    col_img1, col_img2, col_img3 = st.columns([1, 2, 1])
                    with col_img2:
                        st.image(char_image, width=300, output_format='auto')
                except Exception as e:
                    st.warning(f"이미지 로드 실패: {char_img_path}")
            
            # 캐릭터 이름
            st.markdown(f'<div class="character-name">{top_result["name"]}</div>', unsafe_allow_html=True)
            
            # 확률 표시
            st.progress(prob_percent / 100)
            st.markdown(f'<div class="probability-text">확률: {prob_percent:.2f}%</div>', unsafe_allow_html=True)
            
            # 캐릭터 특징 표시
            char_desc = char_info.get('description', '캐릭터 특징이 설정되지 않았습니다.')
            # st.markdown('<div class="description-box">', unsafe_allow_html=True)
            st.markdown("**✨ 캐릭터 특징**")
            st.markdown(char_desc)
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.info("👈 왼쪽에서 웹캠을 켜고 얼굴을 촬영하세요")
    

if __name__ == "__main__":
    main()

