% 源文件夹和目标文件夹路径
sourceFolder = 'E:\实验对比\Ours优化\HCI2imgs\disp0';
targetFolder = 'E:\实验对比\AMdispresults\HCI2img\result';

% 获取源文件夹中所有 PNG 文件的列表
pngFiles = dir(fullfile(sourceFolder, '*.png'));

% 遍历每个 PNG 文件
for k = 1:length(pngFiles)
    % 获取当前文件的完整路径
    currentFile = fullfile(sourceFolder, pngFiles(k).name);
    
    % 读取图像并转换为 intd
    img = imread(currentFile);
    intd = int32(img);  % 将图像转换为 int32 类型
    
    % 应用 medfilt2 函数
    Disparity = medfilt2(squeeze(intd), [3, 3]);
    
    % 生成保存路径
    [~, name, ext] = fileparts(pngFiles(k).name);
    saveFileName = fullfile(targetFolder, [name '_Disparity' ext]);
    
    % 保存结果
    imwrite(uint8(Disparity), saveFileName);  % 将 Disparity 转换为 uint8 类型并保存
end
