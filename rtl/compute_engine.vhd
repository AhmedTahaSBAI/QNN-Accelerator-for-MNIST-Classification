library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.types_pkg.all;

-- ============================================================
-- COMPUTE ENGINE
-- ============================================================
-- Contains:
--   - 128 parallel neuron wrappers
--
-- Each neuron contains:
--   - MAC
--   - Bias Adder
--   - ReLU
--
-- Requantization is shared at top level to avoid duplicating
-- the 32x32 fixed-point multiplier 128 times.
--
-- This block is the parallel pre-requantization datapath.
-- Controlled externally by the global FSM.
-- ============================================================

entity compute_engine is
    generic (
        NUM_NEURONS : integer := 128
    );

    port (

        ----------------------------------------------------------------
        -- Global signals
        ----------------------------------------------------------------
        clk            : in  std_logic;
        rst            : in  std_logic;

        ----------------------------------------------------------------
        -- Control signals from global FSM
        ----------------------------------------------------------------
        clr_acc        : in  std_logic;
        en_mac         : in  std_logic;
        bias_en        : in  std_logic;
        relu_en        : in  std_logic;
        use_relu       : in  std_logic;
        neuron_enable  : in STD_LOGIC_VECTOR(NUM_NEURONS-1 downto 0);

        ----------------------------------------------------------------
        -- Shared neuron input
        ----------------------------------------------------------------
        x_in           : in  signed(7 downto 0);
        input_zero_point_in : in signed(7 downto 0);

        ----------------------------------------------------------------
        -- Per-neuron weights
        ----------------------------------------------------------------
        weights_in     : in weight_vec_t;
        weight_zero_point_in : in signed(7 downto 0);

        ----------------------------------------------------------------
        -- Per-neuron bias
        ----------------------------------------------------------------
        bias_in        : in bias_vec_t;

        ----------------------------------------------------------------
        -- Outputs before shared requantizer
        ----------------------------------------------------------------
        requant_in_out : out bias_vec_t

    );

end entity;

architecture rtl of compute_engine is

begin

    ----------------------------------------------------------------
    -- Generate 128 parallel neurons
    ----------------------------------------------------------------
    gen_neurons : for i in 0 to NUM_NEURONS-1 generate

        neuron_inst : entity work.neuron_wrapper
            port map (

                clk            => clk,
                rst            => rst,

                ----------------------------------------------------------------
                -- Control
                ----------------------------------------------------------------
                clr_acc        => clr_acc,
                en_mac         => en_mac,
                bias_en        => bias_en,
                relu_en        => relu_en,
                use_relu       => use_relu,
                neuron_enable  => neuron_enable(i),
                ----------------------------------------------------------------
                -- Datapath
                ----------------------------------------------------------------
                x              => x_in,
                input_zero_point => input_zero_point_in,

                w              => weights_in(i),
                weight_zero_point => weight_zero_point_in,

                bias           => bias_in(i),

                ----------------------------------------------------------------
                -- Output
                ----------------------------------------------------------------
                requant_in     => requant_in_out(i)

            );

    end generate;

end architecture;
