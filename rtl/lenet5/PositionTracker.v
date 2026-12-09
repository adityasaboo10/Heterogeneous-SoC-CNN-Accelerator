// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Aditya Saboo, Pratibha Verma, IIT Indore
`timescale 1ns / 1ps
//between rd_start and a valid pixel generation there is delay of 4 clk cycles
module PositionTracker #(
    parameter K_size      = 3, 
    parameter LB_size     = 256, 
    parameter NUM_ENGINES = 6
)(
    input                    clk_50M, 
    input                    rst, 
    input                    rd_start, 
    input                    master_start, 
    input  [8:0]             active_width,
    output reg [7:0]         base_pos, 
    output reg               all_strides_done, 
    output [NUM_ENGINES-1:0] vec_valid_tree
);     
    
    wire [8:0] last_read;
    wire [8:0]  last_window;
    
    assign last_read = active_width - 1;
    assign last_window = active_width - K_size;
    
    wire window_valid;
    assign window_valid = (rd_start || reading_active) && (rd_counter <= last_window);

    reg [7:0] rd_counter;
    reg     reading_active;
    
    // 3-stage pipeline to absorb Line_Buffer latency (Cycles 1, 2, 3)
    reg [2:0] valid_pipeline;

    // 4th stage tree replication register for physical fanout isolation (Cycle 4)
    (* max_fanout = 4 *) (* equivalent_register_removal = "no" *)
    reg [NUM_ENGINES-1:0] vec_valid_delayed_tree;

    assign vec_valid_tree = vec_valid_delayed_tree;  
    integer e;

    always @(posedge clk_50M or negedge rst) begin
        if (!rst ||!master_start) begin
            base_pos               <= 8'd0;
            all_strides_done       <= 1'b0;
            rd_counter             <= 8'd0;
            reading_active         <= 1'b0;
            valid_pipeline         <= 3'b000;
            vec_valid_delayed_tree <= {NUM_ENGINES{1'b0}};
        end
        else begin
            // 1. Shift valid pipeline across clock cycles //3 cycle delay
            valid_pipeline <= {valid_pipeline[1:0],window_valid};

            // 2. Register tree from valid_pipeline[2] (4th total cycle delay)
            for (e = 0; e < NUM_ENGINES; e = e + 1) begin
                vec_valid_delayed_tree[e] <= valid_pipeline[2];
            end

            all_strides_done <= 1'b0;

            // 4. Stride counter and base_pos generation
            if(rd_start) begin  //added to reduce extra cycle latency
                reading_active <= 1'b1;
                base_pos <= 8'd1;
                rd_counter <= 8'd1;
            end 
            else if (reading_active) begin
                if (rd_counter < last_read) begin
                    base_pos   <= base_pos + 1'b1;
                    rd_counter <= rd_counter + 1'b1;
                end
                else begin
                    all_strides_done <= 1'b1;
                    reading_active   <= 1'b0;
                    rd_counter       <= 8'd0;
                    base_pos         <= 8'd0;
                end
            end 
        end
    end

endmodule
