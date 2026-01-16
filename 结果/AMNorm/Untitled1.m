
x = 1:10;  
%   x=-10:1:10;

y = normpdf(x, 0, 1);  


% figure,plot(x);
% hold on

figure,plot(x,y);
% hold off