module sizing(input [3:0] a, input [3:0] b, input signed [3:0] s, input [7:0] u,
    output [7:0] sum, diff, product, neg, inv, lshift, nested, cat, mixed, pick, extend_s,
    output signed [7:0] sprod, output lt, eq, cmp, output [7:0] scmp, bitfill, cast_sum);
    assign sum = a + b;
    assign diff = a - b;
    assign product = a * b;
    assign neg = -a;
    assign inv = ~a;
    assign lshift = a << 2;
    assign nested = (a + b) >> 1;
    assign cat = {a + b, a - b};
    assign mixed = s + u;
    assign pick = a[0] ? s : u;
    assign extend_s = s;
    assign sprod = s * s;
    assign lt = s < u;
    assign eq = s == u;
    assign cmp = s < 0;
    assign scmp = (s < 4'sd1);
    assign bitfill = a == '1;
    assign cast_sum = $unsigned(a + b);
endmodule
