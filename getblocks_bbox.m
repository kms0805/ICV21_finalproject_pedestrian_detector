function blocks = getblocks_bbox()
% GETBLOCKS_BBOX Generate candidate block regions for cascade training.
%   Returns Nx4 matrix of [x1 y1 x2 y2] block bounding boxes within a 64x128 window.

WIN_W = 64;
WIN_H = 128;
STRIDES = [4 6];

% Generate block sizes: square, tall (1:2), and wide (2:1)
block_sizes = [];
for s = 12:2:WIN_W
    block_sizes = [block_sizes; s s; s 2*s];
end
for s = 12:2:(WIN_W/2)
    block_sizes = [block_sizes; 2*s s];
end

% Generate starting points for each valid (block_size, stride) combination
blocks = [];
for i = 1:size(block_sizes, 1)
    bw = block_sizes(i, 1);
    bh = block_sizes(i, 2);
    for stride = STRIDES
        if mod(WIN_W - bw, stride) == 0 && mod(WIN_H - bh, stride) == 0
            sx = 1:stride:(WIN_W - bw + 1);
            sy = 1:stride:(WIN_H - bh + 1);
            [gx, gy] = meshgrid(sx, sy);
            starts = [gx(:), gy(:)];
            ends = starts + [bw bh] - 1;
            blocks = [blocks; starts, ends];
        end
    end
end
blocks = unique(blocks, 'rows');
end
