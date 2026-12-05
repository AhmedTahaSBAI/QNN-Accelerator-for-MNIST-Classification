-- ============================================================
-- qnn_core.vhd
-- ============================================================
-- Reusable QNN accelerator core
--
-- Features:
--   - 128 parallel neurons
--   - ROM-based weights
--   - ROM-based biases
--   - Synchronous BRAM-friendly architecture
--   - Proper ROM latency alignment
--   - HL1 / HL2 / OUTPUT support
--   - Output layer masking (10 neurons only)
--   - Activation storage registers
--   - QAT quantization integration
--
-- ============================================================

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

use work.types_pkg.all;
use work.qnn_params_pkg.all;

entity qnn_core is
    port(

        --------------------------------------------------------
        -- GLOBAL
        --------------------------------------------------------
        clk         : in std_logic;
        rst         : in std_logic;
        start       : in std_logic;

        --------------------------------------------------------
        -- INPUT IMAGE
        --------------------------------------------------------
        image_addr  : out std_logic_vector(9 downto 0);
        image_pixel : in  std_logic_vector(7 downto 0);

        --------------------------------------------------------
        -- OUTPUT
        --------------------------------------------------------
        prediction  : out std_logic_vector(3 downto 0);

        done        : out std_logic
    );
end entity;

architecture rtl of qnn_core is

    ------------------------------------------------------------
    -- CONSTANTS
    ------------------------------------------------------------
    constant N_NEURONS : integer := 128;

    ------------------------------------------------------------
    -- FSM
    ------------------------------------------------------------
    signal current_layer :
        integer range 0 to 3;

    signal input_idx :
        integer range 0 to 783;

    signal neuron_idx :
        integer range 0 to 127;

    ------------------------------------------------------------
    -- CONTROL
    ------------------------------------------------------------
    signal clr_acc       : std_logic;
    signal en_mac        : std_logic;
    signal bias_en       : std_logic;
    signal relu_en       : std_logic;
    signal use_relu      : std_logic;
    signal requant_en    : std_logic;
    signal store_act     : std_logic;
    signal argmax_start  : std_logic;

    attribute MAX_FANOUT : integer;

    attribute MAX_FANOUT of use_relu : signal is 32;
    ------------------------------------------------------------
    -- ACTIVATION REGISTERS
    ------------------------------------------------------------
    signal hl1_activations :
        act_vec_t;

    signal hl2_activations :
        act_vec_t;

    ------------------------------------------------------------
    -- WEIGHT BUSES
    ------------------------------------------------------------
    signal hl1_weight_bus :
        weight_vec_t;
    signal hl2_weight_bus :
        weight_vec_t;

    signal out_weight_bus :
        weight_vec_t;

    signal active_weight_bus :
        weight_vec_t ;

    signal hl1_weight_en :
        std_logic;

    signal hl2_weight_en :
        std_logic;

    signal out_weight_en :
        std_logic;

    ------------------------------------------------------------
    -- BIAS DATA
    ------------------------------------------------------------
    signal hl1_bias_value:
        bias_t;

    signal hl2_bias_value:
        bias_t;

    signal out_bias_value:
         bias_t;

    signal active_bias_value:
         bias_t;

    signal active_bias_bus:
         bias_vec_t ;

    signal hl1_bias_en :
        std_logic;

    signal hl2_bias_en :
        std_logic;

    signal out_bias_en :
        std_logic;
    

    ------------------------------------------------------------
    -- INPUT PIPELINE
    ------------------------------------------------------------
    signal x_input :
        signed(7 downto 0);

    signal x_input_reg :
        signed(7 downto 0);

    ------------------------------------------------------------
    -- ROM ADDRESSES
    ------------------------------------------------------------
    signal hl1_addr :
        std_logic_vector(9 downto 0);

    signal hl2_addr :
        std_logic_vector(7 downto 0);

    signal out_addr :
        std_logic_vector(7 downto 0);

    ------------------------------------------------------------
    -- BIAS ADDRESSES
    ------------------------------------------------------------
    signal bias_addr_128 :
        std_logic_vector(6 downto 0);

    signal bias_addr_10 :
        std_logic_vector(3 downto 0);

    ------------------------------------------------------------
    -- COMPUTE OUTPUTS
    ------------------------------------------------------------
    signal neuron_outputs :
        act_vec_t;

    signal pre_requant_outputs :
        bias_vec_t;

    signal output_scores :
        out_vec_t;

    signal prediction_idx :
        integer range 0 to 9;

    ------------------------------------------------------------
    -- ENABLE VECTOR
    ------------------------------------------------------------
    signal neuron_enable :
        std_logic_vector(127 downto 0);

    ------------------------------------------------------------
    -- QUANTIZATION
    ------------------------------------------------------------
    signal multiplier :
        signed(31 downto 0);

    signal shift :
        integer range 0 to 31;

    signal zero_point :
        signed(7 downto 0);

    signal input_zero_point :
        signed(7 downto 0);

    signal weight_zero_point :
        signed(7 downto 0);

    ------------------------------------------------------------
    -- SHARED REQUANTIZER STREAM
    ------------------------------------------------------------
    signal rq_limit :
        integer range 0 to 128;

    signal rq_feed_count :
        integer range 0 to 128;

    signal rq_feed_index :
        integer range 0 to 127;

    signal rq_feed_active :
        std_logic;

    type rq_index_pipe_t is array (0 to 3) of integer range 0 to 127;

    signal rq_index_pipe :
        rq_index_pipe_t;

    signal shared_requant_input :
        signed(31 downto 0);

    signal shared_requant_output :
        signed(7 downto 0);

    signal shared_requant_valid :
        std_logic;

    ------------------------------------------------------------
    -- SYNTHESIS PRESERVATION
    ------------------------------------------------------------
    -- Vivado can otherwise decide that the shared-requant stream
    -- makes the parallel compute datapath removable. These attributes
    -- keep the intended QNN hierarchy visible in synthesis reports.
    attribute keep : string;
    attribute keep_hierarchy : string;

    attribute keep of pre_requant_outputs : signal is "true";
    attribute keep of neuron_outputs : signal is "true";
    attribute keep of shared_requant_input : signal is "true";
    attribute keep of shared_requant_output : signal is "true";

    attribute keep_hierarchy of compute_inst : label is "yes";
    attribute keep_hierarchy of shared_requant_inst : label is "yes";

    function digit_count(
        value : natural
    ) return natural is
        variable count : natural := 1;
        variable temp  : natural := value;
    begin
        while temp >= 10 loop
            temp := temp / 10;
            count := count + 1;
        end loop;

        return count;
    end function;

    function make_weight_file(
        prefix : string;
        idx    : natural
    ) return string is
        constant DIGITS     : natural := digit_count(idx);
        constant NAME_LEN   : natural := 4 + prefix'length + 2 + DIGITS + 4;
        variable result     : string(1 to NAME_LEN);
        variable pos        : natural := 1;
        variable temp       : natural := idx;
        variable divisor    : natural := 1;

        procedure append_char(
            ch : character
        ) is
        begin
            result(pos) := ch;
            pos := pos + 1;
        end procedure;
    begin
       

        for i in prefix'range loop
            append_char(prefix(i));
        end loop;

        append_char('_');
        append_char('n');

        for i in 1 to DIGITS - 1 loop
            divisor := divisor * 10;
        end loop;

        while divisor > 0 loop
            append_char(character'val(character'pos('0') + temp / divisor));
            temp := temp mod divisor;
            divisor := divisor / 10;
        end loop;

        append_char('.');
        append_char('m');
        append_char('e');
        append_char('m');

        return result;
    end function;

   

begin

    hl1_weight_en <= '1' when current_layer = 1 else '0';
    hl2_weight_en <= '1' when current_layer = 2 else '0';
    out_weight_en <= '1' when current_layer = 3 else '0';

    hl1_bias_en <= '1' when current_layer = 1 else '0';
    hl2_bias_en <= '1' when current_layer = 2 else '0';
    out_bias_en <= '1' when current_layer = 3 else '0';

    ------------------------------------------------------------
    -- GLOBAL FSM
    ------------------------------------------------------------
    fsm_inst : entity work.global_fsm
        port map(

            clk             => clk,
            rst             => rst,
            start           => start,

            current_layer   => current_layer,
            input_idx       => input_idx,
            neuron_idx      => neuron_idx,
            neuron_enable   => neuron_enable,
            clr_acc         => clr_acc,
            en_mac          => en_mac,
            bias_en         => bias_en,
            relu_en         => relu_en,
            requant_en      => requant_en,
            use_relu        => use_relu,

            store_act       => store_act,
            argmax_start    => argmax_start,

            done            => done
        );

    ------------------------------------------------------------
    -- INPUT ROUTING
    ------------------------------------------------------------
    process(current_layer,
            input_idx,
            image_pixel,
            hl1_activations,
            hl2_activations)
    begin

        case current_layer is

            ----------------------------------------------------
            -- HL1
            ----------------------------------------------------
            when 1 =>
                x_input <= signed(image_pixel);

            ----------------------------------------------------
            -- HL2
            ----------------------------------------------------
            when 2 =>
                x_input <= hl1_activations(input_idx);

            ----------------------------------------------------
            -- OUTPUT
            ----------------------------------------------------
            when 3 =>
                x_input <= hl2_activations(input_idx);

            when others =>
                x_input <= (others => '0');

        end case;

    end process;

    ------------------------------------------------------------
    -- ROM LATENCY ALIGNMENT
    ------------------------------------------------------------
    process(clk)
    begin

        if rising_edge(clk) then

            x_input_reg <= x_input;

        end if;

    end process;

    ------------------------------------------------------------
    -- ROM ADDRESSING
    ------------------------------------------------------------
    hl1_addr <=
        std_logic_vector(
            to_unsigned(input_idx, 10)
        );

    image_addr <= hl1_addr;

    hl2_addr <=
        std_logic_vector(
            to_unsigned(input_idx, 8)
        ) when current_layer = 2 else
        (others => '0');

    out_addr <=
        std_logic_vector(
            to_unsigned(input_idx, 8)
        ) when current_layer = 3 else
        (others => '0');

    ------------------------------------------------------------
    -- BIAS ADDRESSING
    ------------------------------------------------------------
    bias_addr_128 <=
        std_logic_vector(
            to_unsigned(neuron_idx, 7)
        );

    bias_addr_10 <=
        std_logic_vector(
            to_unsigned(neuron_idx, 4)
        ) when current_layer = 3 else
        (others => '0');

    ------------------------------------------------------------
    -- HL1 WEIGHT ROMS
    ------------------------------------------------------------
    gen_hl1_roms :

    for i in 0 to 127 generate

    begin

        hl1_rom_inst : entity work.weight_rom

            generic map(

                MEM_FILE =>
                    make_weight_file("hl1", i),

                DEPTH =>
                    784
            )

            port map(

                clk      => clk,
                en       => hl1_weight_en,
                addr     => hl1_addr,
                data_out => hl1_weight_bus(i)
            );

    end generate;

    ------------------------------------------------------------
    -- HL2 WEIGHT ROMS
    ------------------------------------------------------------
    gen_hl2_roms :

    for i in 0 to 127 generate

    begin

        hl2_rom_inst : entity work.weight_rom

            generic map(

                MEM_FILE =>
                    make_weight_file("hl2", i),

                DEPTH =>
                    128,

                ADDR_WIDTH =>
                    8
            )

            port map(

                clk      => clk,
                en       => hl2_weight_en,
                addr     => hl2_addr,
                data_out => hl2_weight_bus(i)
            );

    end generate;

    ------------------------------------------------------------
    -- OUTPUT WEIGHT ROMS
    ------------------------------------------------------------
    gen_out_roms :

    for i in 0 to 9 generate

    begin

        out_rom_inst : entity work.weight_rom

            generic map(

                MEM_FILE =>
                    make_weight_file("out", i),

                DEPTH =>
                    128,

                ADDR_WIDTH =>
                    8
            )

            port map(

                clk      => clk,
                en       => out_weight_en and neuron_enable(i),
                addr     => out_addr,
                data_out => out_weight_bus(i)
            );

    end generate;

    ------------------------------------------------------------
    -- UNUSED OUTPUT NEURONS = 0
    ------------------------------------------------------------
    gen_unused_out :

    for i in 10 to 127 generate

    begin

        out_weight_bus(i) <=
            (others => '0');

    end generate;

    ------------------------------------------------------------
    -- HL1 BIAS ROM
    ------------------------------------------------------------
    hl1_bias_rom : entity work.bias_rom

        generic map(

            MEM_FILE =>
                "bias_hl1.mem",

            DEPTH =>
                128,

            ADDR_WIDTH =>
                7
        )

        port map(

            clk      => clk,
            en       => hl1_bias_en,

            addr     => bias_addr_128,

            data_out => hl1_bias_value
        );

    ------------------------------------------------------------
    -- HL2 BIAS ROM
    ------------------------------------------------------------
    hl2_bias_rom : entity work.bias_rom

        generic map(

            MEM_FILE =>
                "bias_hl2.mem",

            DEPTH =>
                128,

            ADDR_WIDTH =>
                7
        )

        port map(

            clk      => clk,
            en       => hl2_bias_en,

            addr     => bias_addr_128,

            data_out => hl2_bias_value
        );

    ------------------------------------------------------------
    -- OUTPUT BIAS ROM
    ------------------------------------------------------------
    out_bias_rom : entity work.bias_rom

        generic map(

            MEM_FILE =>
                "bias_out.mem",

            DEPTH =>
                10,

            ADDR_WIDTH =>
                4
        )

        port map(

            clk      => clk,
            en       => out_bias_en,

            addr     => bias_addr_10,

            data_out => out_bias_value
        );

    ------------------------------------------------------------
    -- ACTIVE BUS SELECTION
    ------------------------------------------------------------
    process(current_layer,
            hl1_weight_bus,
            hl2_weight_bus,
            out_weight_bus,
            hl1_bias_value,
            hl2_bias_value,
            out_bias_value)
    begin

        case current_layer is

            when 1 =>

                active_weight_bus <=
                    hl1_weight_bus;

                active_bias_value <=
                    hl1_bias_value;
            
            when 2 =>

                active_weight_bus <=
                    hl2_weight_bus;

                active_bias_value <=
                    hl2_bias_value;

            when 3 =>

                active_weight_bus <=
                    out_weight_bus;

                active_bias_value <=
                    out_bias_value;

            when others =>

                for i in 0 to 127 loop

                    active_weight_bus(i) <=
                        (others => '0');

                end loop;

                active_bias_value <=
                    (others => '0');

        end case;

    end process;

    ------------------------------------------------------------
    -- ACTIVE BIAS BROADCAST
    ------------------------------------------------------------
    gen_active_bias_bus :
    for i in 0 to 127 generate
    begin

        active_bias_bus(i) <=
            active_bias_value;

    end generate;

    ------------------------------------------------------------
    -- QUANTIZATION PARAMETER SELECTION
    ------------------------------------------------------------
    process(current_layer)
    begin

        case current_layer is

            when 1 =>

                multiplier <=
                    to_signed(HL1_M_FIXED, 32);

                shift <=
                    HL1_SHIFT;

                zero_point <=
                    to_signed(HL1_ZP_OUT, 8);

                input_zero_point <=
                    to_signed(HL1_ZP_IN, 8);

                weight_zero_point <=
                    to_signed(HL1_ZP_W, 8);

            when 2 =>

                multiplier <=
                    to_signed(HL2_M_FIXED, 32);

                shift <=
                    HL2_SHIFT;

                zero_point <=
                    to_signed(HL2_ZP_OUT, 8);

                input_zero_point <=
                    to_signed(HL2_ZP_IN, 8);

                weight_zero_point <=
                    to_signed(HL2_ZP_W, 8);

            when 3 =>

                multiplier <=
                    to_signed(OUT_M_FIXED, 32);

                shift <=
                    OUT_SHIFT;

                zero_point <=
                    to_signed(OUT_ZP_OUT, 8);

                input_zero_point <=
                    to_signed(OUT_ZP_IN, 8);

                weight_zero_point <=
                    to_signed(OUT_ZP_W, 8);

            when others =>

                multiplier <=
                    (others => '0');

                shift <=
                    0;

                zero_point <=
                    (others => '0');

                input_zero_point <=
                    (others => '0');

                weight_zero_point <=
                    (others => '0');

        end case;

    end process;

    ------------------------------------------------------------
    -- COMPUTE ENGINE
    ------------------------------------------------------------
    compute_inst : entity work.compute_engine

        port map(

            clk             => clk,
            rst             => rst,

            clr_acc         => clr_acc,
            en_mac          => en_mac,
            bias_en         => bias_en,
            relu_en         => relu_en,
            neuron_enable  => neuron_enable,

            use_relu        => use_relu,

            x_in            => x_input_reg,
            input_zero_point_in => input_zero_point,

            weights_in      => active_weight_bus,
            weight_zero_point_in => weight_zero_point,

            bias_in         => active_bias_bus,

            requant_in_out  => pre_requant_outputs
        );

    ------------------------------------------------------------
    -- SHARED PIPELINED REQUANTIZER
    ------------------------------------------------------------
    rq_limit <=
        128 when current_layer = 1 or current_layer = 2 else
        10  when current_layer = 3 else
        0;

    rq_feed_active <=
        '1' when requant_en = '1' and rq_feed_count < rq_limit
        else '0';

    rq_feed_index <=
        rq_feed_count when rq_feed_count < 128
        else 127;

    shared_requant_input <=
        pre_requant_outputs(rq_feed_index)
        when rq_feed_active = '1'
        else (others => '0');

    shared_requant_inst : entity work.requantizer
        port map (
            clk           => clk,
            rst           => rst,
            en            => rq_feed_active,
            acc_in        => shared_requant_input,
            multiplier    => multiplier,
            shift         => shift,
            zero_point    => zero_point,
            y_out         => shared_requant_output,
            valid_out     => shared_requant_valid
        );

    process(clk)
    begin

        if rising_edge(clk) then

            if rst = '1' or requant_en = '0' then

                rq_feed_count <= 0;

                for i in 0 to 3 loop
                    rq_index_pipe(i) <= 0;
                end loop;

            else

                rq_index_pipe(0) <= rq_feed_index;
                rq_index_pipe(1) <= rq_index_pipe(0);
                rq_index_pipe(2) <= rq_index_pipe(1);
                rq_index_pipe(3) <= rq_index_pipe(2);
                

                if rq_feed_active = '1' then
                    rq_feed_count <= rq_feed_count + 1;
                end if;

                if shared_requant_valid = '1' then

                    if current_layer = 1 or current_layer = 2 then
                        neuron_outputs(rq_index_pipe(3)) <=
                            shared_requant_output;

                    elsif current_layer = 3 and rq_index_pipe(3) < 10 then
                        neuron_outputs(rq_index_pipe(3)) <=
                            shared_requant_output;

                    end if;

                end if;

            end if;

        end if;

    end process;

    ------------------------------------------------------------
    -- STORE ACTIVATIONS
    ------------------------------------------------------------
    process(clk)
    begin

        if rising_edge(clk) then

            if store_act = '1' then

                case current_layer is

                    ------------------------------------------------
                    -- STORE HL1
                    ------------------------------------------------
                    when 1 =>

                        hl1_activations <=
                            neuron_outputs;

                    ------------------------------------------------
                    -- STORE HL2
                    ------------------------------------------------
                    when 2 =>

                        hl2_activations <=
                            neuron_outputs;

                    when others =>
                        null;

                end case;

            end if;

        end if;

    end process;

    ------------------------------------------------------------
    -- OUTPUT SCORES FOR ARGMAX
    ------------------------------------------------------------
    gen_output_scores :
    for i in 0 to 9 generate
    begin

        output_scores(i) <=
            neuron_outputs(i);

    end generate;

    ------------------------------------------------------------
    -- ARGMAX
    ------------------------------------------------------------
    argmax_inst : entity work.argmax

        port map(

            clk         => clk,
            rst         => rst,
            
            en_argmax   => argmax_start,
            data_in     => output_scores,

            max_idx     => prediction_idx
                    );

    prediction <= std_logic_vector(to_unsigned(prediction_idx, 4));

end architecture;
