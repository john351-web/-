clear all; close all; clc;  
addpath(genpath('./')); % 确保添加了所有必要的路径  
  
% 定义文件夹路径  
folder1 = 'E:\实验对比\AMdispresults\Lytro\disp1';  
folder2 = 'E:\实验对比\引导滤波\Mutually guided image filtering\Lytrocenterview';  
outputFolder = 'E:\实验对比\引导滤波\Lytro\result';  
  
% 确保输出文件夹存在  
if ~exist(outputFolder, 'dir')  
    mkdir(outputFolder);  
end  
  
% 获取文件夹1中的所有png文件名  
files1 = dir(fullfile(folder1, '*.png'));  
  
% 遍历文件夹1中的所有文件  
for k = 1:length(files1)  
    baseFileName = files1(k).name;  
    disp(baseFileName);
      
%     % 尝试移除扩展名  
%     [baseFileNameNoExt, ~] = split(baseFileName, '.');  
%     baseFileNameNoExt = baseFileNameNoExt(1:end-4); % 假设扩展名总是.png，长度为4  
      
    % 尝试在文件夹2中找到相同名称的文件  
    fullFile2 = fullfile(folder2, baseFileName);  
    if exist(fullFile2, 'file')  
        % 读取图片  
        I = imresize(im2double(imread(fullfile(folder1, baseFileName))), 1);  
        I2 = imresize(im2double(imread(fullFile2)), 1);  
          
        % 参数设置  
        alpha_t = .005; % 可以调整  
        alpha_r = 0.02; % 可以调整  
        N_iter = 10;  
        mode = 0;   
          
        % 执行muGIF函数  
        tic  
        [T, ~] = muGIF(I, I2, alpha_t, alpha_r, N_iter, mode);  
        T = mat2gray(T); % 转换为灰度图  
        toc  
          
        % 保存结果  
        outputFile = fullfile(outputFolder, baseFileName);  
        imwrite(T, outputFile);  
          
        fprintf('Processed %s and saved to %s\n', baseFileName, outputFile);  
    else  
        fprintf('No matching file found for %s in %s\n', baseFileName, folder2);  
    end  
end