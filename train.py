import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import os
from glob import glob
from sklearn.model_selection import train_test_split
import numpy as np
from tqdm import tqdm

# --------------------------
# 설정
# --------------------------
DATA_DIR = "./people"
BATCH_SIZE = 64
LEARNING_RATE = 0.001
NUM_EPOCHS = 50
NUM_CLASSES = 9  # 00-08까지 9개 클래스
IMG_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cuda")
BEST_MODEL_PATH = "best_model.pth"

print(f"사용 디바이스: {DEVICE}")

# --------------------------
# 데이터셋 클래스
# --------------------------
class PeopleDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        
        try:
            image = Image.open(image_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, label
        except Exception as e:
            print(f"이미지 로딩 실패: {image_path}, 오류: {e}")
            # 더미 이미지 반환
            dummy_image = Image.new('RGB', (IMG_SIZE, IMG_SIZE), color='black')
            if self.transform:
                dummy_image = self.transform(dummy_image)
            return dummy_image, label

# --------------------------
# 데이터 로드 및 분할
# --------------------------
def load_data(data_dir, num_classes=9):
    """데이터 로드 및 train/val 분할"""
    image_paths = []
    labels = []
    
    # 00부터 08까지의 클래스 폴더에서 이미지 수집
    for class_idx in range(num_classes):
        class_folder = os.path.join(data_dir, f"{class_idx:02d}")
        
        if not os.path.exists(class_folder):
            print(f"경고: {class_folder} 폴더가 존재하지 않습니다.")
            continue
        
        # 이미지 파일 찾기
        image_files = glob(os.path.join(class_folder, "*.jpg"))
        image_files.extend(glob(os.path.join(class_folder, "*.jpeg")))
        image_files.extend(glob(os.path.join(class_folder, "*.png")))
        
        print(f"클래스 {class_idx:02d}: {len(image_files)}개 이미지 발견")
        
        for img_path in image_files:
            image_paths.append(img_path)
            labels.append(class_idx)
    
    print(f"\n총 {len(image_paths)}개 이미지 수집 완료")
    
    # Train/Val 분할 (80:20)
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"Train: {len(train_paths)}개")
    print(f"Validation: {len(val_paths)}개")
    
    return train_paths, val_paths, train_labels, val_labels

# --------------------------
# 데이터 전처리
# --------------------------
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# --------------------------
# 모델 정의 (ResNet50 전이학습)
# --------------------------
def create_model(num_classes=9):
    """ResNet50 기반 전이학습 모델"""
    model = models.resnet50(pretrained=True)
    
    # 마지막 레이어 교체
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)
    
    return model

# --------------------------
# 학습 함수
# --------------------------
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs):
    best_val_acc = 0.0
    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []
    
    for epoch in range(num_epochs):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"{'='*50}")
        
        # 학습 모드
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        train_bar = tqdm(train_loader, desc=f"Train [{epoch+1}/{num_epochs}]")
        for images, labels in train_bar:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # 통계
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            train_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        train_loss = running_loss / len(train_loader)
        train_acc = 100. * correct / total
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        
        # 검증
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            val_bar = tqdm(val_loader, desc=f"Val   [{epoch+1}/{num_epochs}]")
            for images, labels in val_bar:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                val_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100.*correct/total:.2f}%'
                })
        
        val_loss = val_loss / len(val_loader)
        val_acc = 100. * correct / total
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # 최고 성능 모델 저장
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'train_loss': train_loss,
            }, BEST_MODEL_PATH)
            print(f"✓ 최고 성능 모델 저장! (Val Acc: {val_acc:.2f}%)")
    
    print(f"\n{'='*50}")
    print(f"학습 완료!")
    print(f"최고 Validation Accuracy: {best_val_acc:.2f}%")
    print(f"최고 성능 모델 저장 위치: {BEST_MODEL_PATH}")
    print(f"{'='*50}")
    
    return {
        'train_losses': train_losses,
        'train_accs': train_accs,
        'val_losses': val_losses,
        'val_accs': val_accs,
        'best_val_acc': best_val_acc
    }

# --------------------------
# 메인 함수
# --------------------------
def main():
    print("="*50)
    print("9-Class People Classification Training")
    print("="*50)
    
    # 데이터 로드
    print("\n[1/5] 데이터 로드 중...")
    train_paths, val_paths, train_labels, val_labels = load_data(DATA_DIR, NUM_CLASSES)
    
    # 데이터셋 및 데이터로더 생성
    print("\n[2/5] 데이터셋 생성 중...")
    train_dataset = PeopleDataset(train_paths, train_labels, transform=train_transform)
    val_dataset = PeopleDataset(val_paths, val_labels, transform=val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    # 모델 생성
    print("\n[3/5] 모델 생성 중...")
    model = create_model(NUM_CLASSES)
    model = model.to(DEVICE)
    
    # Loss 및 Optimizer 설정
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # 학습 스케줄러 (선택사항)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    
    print(f"모델 파라미터 수: {sum(p.numel() for p in model.parameters()):,}")
    
    # 학습
    print("\n[4/5] 학습 시작...")
    history = train_model(model, train_loader, val_loader, criterion, optimizer, NUM_EPOCHS)
    
    # 결과 요약
    print("\n[5/5] 학습 완료!")
    print(f"\n최종 결과:")
    print(f"  - 최고 Validation Accuracy: {history['best_val_acc']:.2f}%")
    print(f"  - 모델 저장 위치: {BEST_MODEL_PATH}")
    
    return model, history

if __name__ == "__main__":
    model, history = main()

