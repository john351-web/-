clc;clear;close all;
%------------------------------------------------------------读取(新)HCI数据
% file_path = '..\代码\LightFieldData\additional\pens\';
file_path = 'E:\dataset-all\HCI\new data\test\bedroom\';
LFformat  = 'png';
flist     = dir(strcat([file_path '*.' LFformat]));
nbFile    = length(flist);
for i=1:nbFile  
    LF(i).Img=im2double(imread(strcat(file_path,flist(i).name)));
end
%-------实验参数, 最小视差d_min, 最大视差d_max, 方差sigma, 匹配窗口的大小W：WxW
d_min     = -0.5; delta = 0.01; d_max = 0.5;  sigma = 0.25; W = 5 ;%参数
tic
%-------------------------------------------------------------------核心代码
H         = fspecial('gaussian',[W,W],0.25*W);
I         = LF(41).Img;%参考视图
[h,w,~]   = size(I);
Xout      = zeros(h,w,nbFile);
d_        = 1:length(d_min:delta:d_max); 
CostV     = zeros(length(d_),h,w);
y         = repmat((1:w),h,1);      x        = repmat((1:h)',1,w);
u         = sqrt(nbFile);           ur       = floor(u/2); 
v         = sqrt(nbFile);           vr       = floor(v/2);
oi        = repmat((-ur:ur),v,1);   oj       = repmat((-vr:vr)',1,u);
it        = 1;                     Str       = '';
for d     = d_min:delta:d_max
    msg   = sprintf('Processing: %d/%d done!\n',it,length(d_));
    fprintf([Str, msg]), Str = repmat(sprintf('\b'),1,length(msg));
    for k = 1:nbFile           
       yj          = y+d*oj(k);    xi         = x+d*oi(k);
       g           = LF(k).Img;
       g(:,:,1)    = interp2(yj,xi,g(:,:,1),y,x,'LINEAR',0);
       g(:,:,2)    = interp2(yj,xi,g(:,:,2),y,x,'LINEAR',0); 
       g(:,:,3)    = interp2(yj,xi,g(:,:,3),y,x,'LINEAR',0);  
       Xout(:,:,k) = sum(min(max(g,0),1)-I,3);%sigma的取值与Xout的数值范围有关。
    end        
    CostV(it,:,:)  = imfilter(sum(normpdf(Xout,0,sigma),3),H);
%     CostV(it,:,:)  = sum(Xout,3); 
    it             = it+1;
end    
[~,index]          = max(CostV);
intD                    = d_(squeeze(index));
Disparity          = medfilt2(d_(squeeze(index)),[3,3]);   
% figure,imshow(Disparity,[]);title('Disparity');

imwrite(mat2gray(intD), 'E:\实验对比\AMdispresults\Lytro\disp1\0.01O2.png');
imwrite(mat2gray(Disparity), 'E:\实验对比\AMdispresults\Lytro\disp2\0.01O2.png');

toc