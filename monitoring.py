import psutil,torch

def status():
    return {'CPU %':psutil.cpu_percent(),'RAM %':psutil.virtual_memory().percent,'GPU':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Mavjud emas','GPU ajratilgan MB':round(torch.cuda.memory_allocated()/1e6,2) if torch.cuda.is_available() else 0}
