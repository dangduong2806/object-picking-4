import torch

# Đường dẫn đến file best_model.pth
model_path = "./best_model4.pth"  # Sửa đúng đường dẫn của bạn

# Load file .pth
checkpoint = torch.load(model_path, map_location=torch.device('cpu'))

# Kiểm tra xem checkpoint có phải là state_dict trực tiếp hay chứa 'model_state_dict'
if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
    state_dict = checkpoint['model_state_dict']
else:
    state_dict = checkpoint

# Lưu state_dict vào file
output_file = "state_dict.py"
with open(output_file, 'w', encoding='utf-8') as f:
    f.write("hardcoded_state_dict = {\n")
    for key, tensor in state_dict.items():
        try:
            tensor_list = tensor.cpu().numpy().tolist()
            # Dùng repr để đảm bảo format đúng Python syntax
            f.write(f"    '{key}': torch.tensor({repr(tensor_list)}, dtype=torch.float32),\n")
        except Exception as e:
            print(f"Error processing key {key}: {e}")
    f.write("}\n")

print(f"✅ Saved state_dict to {output_file}")